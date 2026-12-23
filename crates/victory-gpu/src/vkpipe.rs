//! The vk side of the title's pipeline states (`VICTORY_BACKEND=vk`, work
//! package P4; `victory-notes/vk/WORK-PACKAGES.md`, `frontend-surface-2026-12-02.md`
//! §3.6 X01-X03 and X08).
//!
//! `pipeline.rs` calls [`make`] at the end of each create entry point, when
//! this process runs on vk and the backend was made. A pipeline then holds a
//! [`VkPso`]:
//!
//! - **compute**: the shader's translation (`Shader::translated`, the same
//!   one the D3D12 host uses) is converted from DXIL to SPIR-V with the
//!   root layout its [`victory_shader::emit::HostShader`] names
//!   (`RootLayout::for_title`, bounded root views: D3, main 12-02; with
//!   `VICTORY_VK_W30_BDA_ROOTS` room-checked device addresses instead,
//!   `RootLayout::bda_rooms`), and the
//!   backend's compile pool is asked for the pipeline at once; the ticket
//!   stays on the PSO ([`VkPso::compute_ticket`]).
//! - **graphics**: every stage is converted at create, each at its own place
//!   in the push block (`RootLayout::push_base`, the vertex or mesh stage
//!   first, then pixel, then geometry), and kept with the [`PsoState`] of the
//!   stream. No Vulkan pipeline exists yet: a `GraphicsKey` bakes the formats
//!   of the targets *as bound* (run 289), so the recorder (P5) asks
//!   [`graphics`] at the draw with the bound formats and gets a ticket, one
//!   per distinct key, cached on the PSO.
//!
//! [`key_of`] is the pure part: the title's [`PsoState`] and the bound
//! formats to a `GraphicsKey`.
//!
//! Not translated (as on the D3D12 host): domain, hull and amplification
//! stages, a title geometry shader beside rectangle lists, and a plain
//! graphics description (`create_graphics`), which carries no state. Such a
//! PSO is [`Kind::Refused`], with the reason, once logged.

use std::collections::HashMap;
use std::ffi::CStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use ash::vk;
use victory_decode::pso::{InputElement, PsoState, subobject_len};
use victory_shader::emit::StaticSampler;
use victory_shader::{Container, FourCC};
use victory_vk::backend::Backend;
use victory_vk::desc::SamplerDesc;
use victory_vk::shader::cache::Key;
use victory_vk::shader::keep::Kept;
use victory_vk::shader::layout::{RootLayout, Spirv, Stage, Target};
use victory_vk::shader::pipeline::{
    Blend, DepthStencil, GraphicsKey, Layouts, PrimeReport, Raster, StencilFace, Ticket,
    VertexAttr, Warmed,
};
use victory_vk::shader::times::{self, Work};

use crate::pipeline::{Shader, Translated};

/// The head of the translation cache's revision string (with the root layout
/// and target, which key themselves). It names the converter dxil-spirv had
/// when the cache was first filled and is **kept verbatim** after the route
/// went: changing a character misses every cached SPIR-V. Bump the emitter's
/// own revision (`direct-spv-vN` in [`revision`]) for a change of output.
pub(crate) const CONVERTER_REV: &str = "dxil-spirv b540c8a2 api-2.79 victory-vk-options/1";

/// The console's own primitive topology types (`pipeline/host.rs`).
const RECTANGLES: u32 = 19;
const QUADS: u32 = 32;

/// `E_FAIL`-free errors: every failure here is a reason in words.
type Why = String;

/// r1z4: why a rectangle-list draw has no pipeline, as `vklist` counts it:
/// the title's own geometry shader needs the stage the rectangles need.
pub(crate) const WHY_RECT_TITLE_GS: &str =
    "a geometry shader drawing rectangle lists (both need the geometry stage)";
/// Whether a pipeline's topology type is the console's rectangle list.
pub(crate) fn is_rect_type(topology_type: u32) -> bool {
    topology_type == RECTANGLES
}

/// r1z4: the rectangle stage could not be made (the reason follows).
pub(crate) const WHY_RECT_NO_STAGE: &str = "no rectangle geometry stage";

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The vk backend, when this process runs on it and it was made.
fn active() -> Option<&'static Backend> {
    if crate::backend::selected() != crate::backend::Backend::Vk {
        return None;
    }
    if cfg!(test) {
        crate::backend::vk_if_made()
    } else {
        crate::backend::vk()
    }
}

/// The pipeline compile pool's load, for the stats overlay: compile jobs
/// queued or being made (the last count if the pool's lock is busy just now:
/// `busy_try` never waits) and jobs finished so far. `(0, 0)` without a
/// backend. Looked at four times a second, by the sampler's thread.
pub(crate) fn compile_load(last_busy: usize) -> (usize, u64) {
    match active() {
        Some(b) => (
            b.compile.busy_try().unwrap_or(last_busy),
            victory_vk::shader::pipeline::jobs_finished(),
        ),
        None => (0, 0),
    }
}

/// Whether this process runs on vk (the stream's state is only read then).
pub(crate) fn wanted() -> bool {
    crate::backend::selected() == crate::backend::Backend::Vk
}

// --- the state of a stream ---------------------------------------------------------------------

/// The graphics state of a pipeline stream, as victory-decode keeps it (the
/// D3D12 path reads the same subobjects into its own types:
/// `GraphicsState::read`).
///
/// # Safety
/// `stream` points at `size` readable bytes of subobjects, each a type then
/// its data padded to 8 bytes, whose input layout (if any) names `NumElements`
/// elements with C-string semantic names.
pub(crate) unsafe fn read_stream(stream: *const u8, size: usize) -> PsoState {
    let mut state = PsoState::default();
    let mut at = 0;
    while at + 8 <= size {
        // SAFETY: inside the stream the caller passes.
        let kind = unsafe { stream.add(at).cast::<u32>().read_unaligned() };
        let Some((len, _)) = crate::pipeline::subobject(kind) else {
            break;
        };
        if at + len > size {
            break;
        }
        if kind == 12 {
            // SAFETY: a whole subobject of this kind lies at `at`.
            if let Some(elements) = unsafe { read_inputs(stream.add(at)) } {
                state.set_inputs(elements);
            }
        } else if let Some(n) = subobject_len(kind) {
            // SAFETY: the subobject's data is `n` bytes at +4, inside it.
            let data = unsafe { std::slice::from_raw_parts(stream.add(at + 4), n) };
            state.read(kind, data, crate::resource::target_format);
        }
        at += len;
    }
    state
}

/// The elements of an input layout subobject (`{type, pad, pointer,
/// count}`; each element `{name, index, format, slot, offset, class,
/// step rate}`, 32 bytes); `None` for a layout without a pointer or past
/// victory-decode's limit.
///
/// # Safety
/// `at` points at a whole input layout subobject.
unsafe fn read_inputs(at: *const u8) -> Option<Vec<InputElement>> {
    // SAFETY: the layout description is at +8.
    let (descs, count) = unsafe {
        (
            at.add(8).cast::<*const u8>().read_unaligned(),
            at.add(16).cast::<u32>().read_unaligned() as usize,
        )
    };
    if descs.is_null() || count > 64 {
        return None;
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        // SAFETY: the layout names `count` elements of 32 bytes.
        let e = unsafe { descs.add(i * 32) };
        // SAFETY: as above; a name is a C string.
        let name = unsafe { CStr::from_ptr(e.cast::<*const std::ffi::c_char>().read_unaligned()) }
            .to_bytes()
            .to_vec();
        // SAFETY: a word within the element.
        let word = |at: usize| unsafe { e.add(at).cast::<u32>().read_unaligned() };
        out.push(InputElement {
            name,
            index: word(8),
            format: word(12),
            slot: word(16),
            offset: word(20),
            class: word(24),
            step_rate: word(28),
        });
    }
    Some(out)
}

// --- PsoState -> GraphicsKey (pure) ------------------------------------------------------------

/// What a draw is into, as the recorder binds it: the format of each render
/// target slot (a DXGI format as the host has it, 0 for none), the depth
/// format (0 for none) and the sample count.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Bound {
    pub(crate) colors: Vec<u32>,
    pub(crate) depth: u32,
    pub(crate) samples: u32,
    /// r1z4: the draw's input assembler topology is the console's rectangle
    /// list, whatever topology type the pipeline declares (the pipeline then
    /// gets the rectangle geometry stage too).
    pub(crate) ia_rects: bool,
}

impl Bound {
    /// `colors` without its trailing empty slots; `samples` at least 1.
    pub(crate) fn new(colors: &[u32], depth: u32, samples: u32) -> Bound {
        let used = colors.iter().rposition(|&f| f != 0).map_or(0, |i| i + 1);
        Bound {
            colors: colors[..used.min(8)].to_vec(),
            depth,
            samples: samples.max(1),
            ia_rects: false,
        }
    }

    /// H23: [`Bound::new`]`(colors, depth, samples).with_rects(rects)` as
    /// words, with no allocation ([`RecentTicket`]'s key): the kept colours
    /// (zeros after them) and their count, then the depth format, the sample
    /// count and the rectangle flag. Two inputs give the same words exactly
    /// when they give equal bounds.
    pub(crate) fn key_words(colors: &[u32], depth: u32, samples: u32, rects: bool) -> BoundKey {
        let used = colors.iter().rposition(|&f| f != 0).map_or(0, |i| i + 1);
        let n = used.min(8);
        let mut k = [0u32; BOUND_KEY_WORDS];
        k[..n].copy_from_slice(&colors[..n]);
        k[8] = n as u32;
        k[9] = depth;
        k[10] = samples.max(1);
        k[11] = u32::from(rects);
        k
    }

    /// The same, drawn with the rectangle list (`ia_rects`) or not.
    pub(crate) fn with_rects(mut self, ia_rects: bool) -> Bound {
        self.ia_rects = ia_rects;
        self
    }
}

/// Words of a [`Bound::key_words`] key.
pub(crate) const BOUND_KEY_WORDS: usize = 12;

/// A [`Bound`] as [`Bound::key_words`] gives it.
pub(crate) type BoundKey = [u32; BOUND_KEY_WORDS];

/// H23 (`VICTORY_VK_REC_OPT`, on unless `0`; through `toggled!`, so an
/// in-run A/B can flip it): the recording CPU cuts of Wave H23 (the
/// graphics PSO's [`RecentTicket`] here; in `vklist` the per-stage bind keep
/// across pipelines, the vertex and index views set again unchanged, and the
/// ready pipeline taken without the wait's clock). Off: as at `621f7e7d2`.
pub(crate) fn rec_opt_on() -> bool {
    crate::toggled!("VICTORY_VK_REC_OPT", on)
}

/// H23: the last (bound formats → ticket) a graphics PSO handed out, read
/// with no lock, no allocation and no hash (a seqlock of atomics). Every
/// draw a recording's own pipeline caches miss came to [`graphics`], which
/// made a `Bound` (a `Vec`), took the PSO's mutex (shared by every recording
/// thread drawing with it) and hashed the key; a PSO is nearly always drawn
/// into one set of formats.
///
/// Written only under the PSO's `tickets` lock (one writer at a time), and
/// only with a pair from that map, which never removes an entry: a read that
/// sees one consistent pair gives the ticket the map holds for its key.
#[derive(Default)]
pub(crate) struct RecentTicket {
    /// Even and not 0: `key` and `ticket` are one pair; odd: being written;
    /// 0: never written.
    seq: std::sync::atomic::AtomicU32,
    key: [std::sync::atomic::AtomicU32; BOUND_KEY_WORDS],
    ticket: AtomicU64,
}

impl RecentTicket {
    /// The ticket kept for `key`, if the pair kept is for `key`.
    pub(crate) fn get(&self, key: &BoundKey) -> Option<Ticket> {
        use std::sync::atomic::fence;
        let s1 = self.seq.load(Ordering::Acquire);
        if s1 == 0 || s1 & 1 != 0 {
            return None;
        }
        let mut same = true;
        for (a, &k) in self.key.iter().zip(key) {
            same &= a.load(Ordering::Relaxed) == k;
        }
        let t = self.ticket.load(Ordering::Relaxed);
        fence(Ordering::Acquire);
        let s2 = self.seq.load(Ordering::Relaxed);
        (same && s1 == s2).then_some(Ticket(t))
    }

    /// Keeps (`key`, `t`). Callers hold the PSO's `tickets` lock.
    pub(crate) fn put(&self, key: &BoundKey, t: Ticket) {
        use std::sync::atomic::fence;
        if self.get(key) == Some(t) {
            // Already kept: no write (the line stays shared).
            return;
        }
        let s = self.seq.load(Ordering::Relaxed);
        // Odd while written (and never 0 after a write: 0 is "empty").
        let odd = s.wrapping_add(1) | 1;
        self.seq.store(odd, Ordering::Relaxed);
        fence(Ordering::Release);
        for (a, &k) in self.key.iter().zip(key) {
            a.store(k, Ordering::Relaxed);
        }
        self.ticket.store(t.0, Ordering::Relaxed);
        let even = match odd.wrapping_add(1) {
            0 => 2,
            e => e,
        };
        self.seq.store(even, Ordering::Release);
    }
}

fn unknown<T>(what: &str, v: u32) -> Result<T, Why> {
    Err(format!("{what} {v} has no Vulkan equivalent"))
}

/// `D3D12_BLEND`.
fn blend_factor(v: u32) -> Result<vk::BlendFactor, Why> {
    use vk::BlendFactor as F;
    Ok(match v {
        1 => F::ZERO,
        2 => F::ONE,
        3 => F::SRC_COLOR,
        4 => F::ONE_MINUS_SRC_COLOR,
        5 => F::SRC_ALPHA,
        6 => F::ONE_MINUS_SRC_ALPHA,
        7 => F::DST_ALPHA,
        8 => F::ONE_MINUS_DST_ALPHA,
        9 => F::DST_COLOR,
        10 => F::ONE_MINUS_DST_COLOR,
        11 => F::SRC_ALPHA_SATURATE,
        14 => F::CONSTANT_COLOR,
        15 => F::ONE_MINUS_CONSTANT_COLOR,
        16 => F::SRC1_COLOR,
        17 => F::ONE_MINUS_SRC1_COLOR,
        18 => F::SRC1_ALPHA,
        19 => F::ONE_MINUS_SRC1_ALPHA,
        20 => F::CONSTANT_ALPHA,
        21 => F::ONE_MINUS_CONSTANT_ALPHA,
        _ => return unknown("blend factor", v),
    })
}

/// `D3D12_BLEND_OP`.
fn blend_op(v: u32) -> Result<vk::BlendOp, Why> {
    Ok(match v {
        1 => vk::BlendOp::ADD,
        2 => vk::BlendOp::SUBTRACT,
        3 => vk::BlendOp::REVERSE_SUBTRACT,
        4 => vk::BlendOp::MIN,
        5 => vk::BlendOp::MAX,
        _ => return unknown("blend operation", v),
    })
}

/// `D3D12_LOGIC_OP`.
fn logic_op(v: u32) -> Result<vk::LogicOp, Why> {
    use vk::LogicOp as L;
    Ok(match v {
        0 => L::CLEAR,
        1 => L::SET,
        2 => L::COPY,
        3 => L::COPY_INVERTED,
        4 => L::NO_OP,
        5 => L::INVERT,
        6 => L::AND,
        7 => L::NAND,
        8 => L::OR,
        9 => L::NOR,
        10 => L::XOR,
        11 => L::EQUIVALENT,
        12 => L::AND_REVERSE,
        13 => L::AND_INVERTED,
        14 => L::OR_REVERSE,
        15 => L::OR_INVERTED,
        _ => return unknown("logic operation", v),
    })
}

/// `D3D12_COMPARISON_FUNC` (1 never .. 8 always).
fn compare_op(v: u32) -> Result<vk::CompareOp, Why> {
    use vk::CompareOp as C;
    Ok(match v {
        1 => C::NEVER,
        2 => C::LESS,
        3 => C::EQUAL,
        4 => C::LESS_OR_EQUAL,
        5 => C::GREATER,
        6 => C::NOT_EQUAL,
        7 => C::GREATER_OR_EQUAL,
        8 => C::ALWAYS,
        _ => return unknown("comparison function", v),
    })
}

/// `D3D12_STENCIL_OP`.
fn stencil_op(v: u32) -> Result<vk::StencilOp, Why> {
    use vk::StencilOp as S;
    Ok(match v {
        1 => S::KEEP,
        2 => S::ZERO,
        3 => S::REPLACE,
        4 => S::INCREMENT_AND_CLAMP,
        5 => S::DECREMENT_AND_CLAMP,
        6 => S::INVERT,
        7 => S::INCREMENT_AND_WRAP,
        8 => S::DECREMENT_AND_WRAP,
        _ => return unknown("stencil operation", v),
    })
}

fn stencil_face(f: &victory_decode::pso::StencilFace) -> Result<StencilFace, Why> {
    Ok(StencilFace {
        fail: stencil_op(f.fail_op)?,
        pass: stencil_op(f.pass_op)?,
        depth_fail: stencil_op(f.depth_fail_op)?,
        compare: compare_op(f.func)?,
    })
}

/// A target with no blending (what an empty slot is keyed as).
fn blend_off() -> Blend {
    Blend {
        enable: false,
        color: (
            vk::BlendFactor::ONE,
            vk::BlendFactor::ZERO,
            vk::BlendOp::ADD,
        ),
        alpha: (
            vk::BlendFactor::ONE,
            vk::BlendFactor::ZERO,
            vk::BlendOp::ADD,
        ),
        write_mask: vk::ColorComponentFlags::RGBA,
        logic_op: None,
    }
}

/// A target the pipeline does not write: no blending and an empty write mask.
fn blend_unwritten() -> Blend {
    Blend {
        write_mask: vk::ColorComponentFlags::empty(),
        ..blend_off()
    }
}

/// The blend state of render target `i`: with independent blending its own
/// entry, else entry 0's. A logic operation replaces blending (D3D12 allows
/// only one of them).
fn blend_of(state: &PsoState, i: usize) -> Result<Blend, Why> {
    let b = &state.blend;
    let t = &b.targets[if b.independent != 0 { i.min(7) } else { 0 }];
    let logic = t.logic_op_enable != 0;
    Ok(Blend {
        enable: t.enable != 0 && !logic,
        color: (blend_factor(t.src)?, blend_factor(t.dest)?, blend_op(t.op)?),
        alpha: (
            blend_factor(t.src_alpha)?,
            blend_factor(t.dest_alpha)?,
            blend_op(t.op_alpha)?,
        ),
        write_mask: vk::ColorComponentFlags::from_raw(u32::from(t.write_mask & 0xf)),
        logic_op: if logic {
            Some(logic_op(t.logic_op)?)
        } else {
            None
        },
    })
}

/// The Vulkan class of a primitive topology type, and whether it is the
/// console's rectangle list. Topology within the class is dynamic. An
/// undefined type (a stream that names none) is triangles.
fn topology_class(v: u32) -> Result<(vk::PrimitiveTopology, bool), Why> {
    use vk::PrimitiveTopology as T;
    Ok(match v {
        0 | 3 | QUADS => (T::TRIANGLE_LIST, false),
        RECTANGLES => (T::TRIANGLE_LIST, true),
        1 => (T::POINT_LIST, false),
        2 => (T::LINE_LIST, false),
        4 => (T::PATCH_LIST, false),
        _ => return unknown("topology type", v),
    })
}

/// `(depth format, stencil format)` of a bound DXIL depth format: each the
/// format when it has that aspect, else undefined.
fn depth_formats(dxgi: u32) -> Result<(vk::Format, vk::Format), Why> {
    if dxgi == 0 {
        return Ok((vk::Format::UNDEFINED, vk::Format::UNDEFINED));
    }
    let Some(info) = victory_vk::fmt::from_dxgi(dxgi) else {
        return unknown("depth format", dxgi);
    };
    let has = |a| info.aspect.contains(a);
    Ok((
        if has(vk::ImageAspectFlags::DEPTH) {
            info.vk
        } else {
            vk::Format::UNDEFINED
        },
        if has(vk::ImageAspectFlags::STENCIL) {
            info.vk
        } else {
            vk::Format::UNDEFINED
        },
    ))
}

/// The vertex input of an input layout: one attribute per element at its
/// slot's next offset (D3D12's append-aligned offset is `0xffffffff`),
/// `locations` the shader's location of each. Formats are the host's.
fn vertex_input(inputs: &[InputElement], locations: &[u32]) -> Result<Vec<VertexAttr>, Why> {
    let mut next = [0u32; 32];
    let mut out = Vec::with_capacity(inputs.len());
    for (i, e) in inputs.iter().enumerate() {
        let Some(info) = victory_vk::fmt::from_dxgi(e.format) else {
            return unknown("vertex format", e.format);
        };
        let slot = e.slot.min(31) as usize;
        let offset = if e.offset == u32::MAX {
            next[slot]
        } else {
            e.offset
        };
        next[slot] = offset + info.block_bytes;
        let per_instance = e.class == 1;
        out.push(VertexAttr {
            location: locations.get(i).copied().unwrap_or(i as u32),
            binding: e.slot,
            format: info.vk,
            offset,
            per_instance,
            divisor: if per_instance { e.step_rate.max(1) } else { 1 },
        });
    }
    Ok(out)
}

/// The `GraphicsKey` of `state` drawn into `bound`; `stages` are the
/// programs' translation-cache keys in link order and `locations` the
/// vertex shader's location of each input element ([`locations`]).
///
/// The formats come from `bound`, not from the state (run 289: a pipeline
/// that declares another format is keyed by what it draws into). Without a
/// depth attachment the depth and stencil tests are off in the key, and
/// without a stencil aspect the stencil test is.
pub(crate) fn key_of(
    state: &PsoState,
    bound: &Bound,
    stages: Vec<(Stage, [u8; 32])>,
    locations: &[u32],
) -> Result<GraphicsKey, Why> {
    let mut color_formats = Vec::with_capacity(bound.colors.len());
    let mut blend = Vec::with_capacity(bound.colors.len());
    for (i, &f) in bound.colors.iter().enumerate() {
        if f == 0 {
            color_formats.push(vk::Format::UNDEFINED);
            blend.push(blend_off());
            continue;
        }
        let Some(info) = victory_vk::fmt::from_dxgi(f) else {
            return unknown("render target format", f);
        };
        color_formats.push(info.vk);
        // D3D12: a render target slot at or past the pipeline's declared count
        // is not written by it, whatever is bound there. Vulkan has no such
        // rule: an attachment the pipeline keys with a write mask of RGBA but
        // the shader has no output for is written with undefined values (zeros
        // on NVIDIA). Key those slots with no write mask.
        if i >= state.target_count as usize {
            blend.push(blend_unwritten());
        } else {
            blend.push(blend_of(state, i)?);
        }
    }
    let (depth_format, stencil_format) = depth_formats(bound.depth)?;
    let r = &state.raster;
    let bias = (r.depth_bias != 0
        || r.depth_bias_clamp.to_bits() != 0
        || r.slope_scaled_depth_bias.to_bits() != 0)
        .then(|| {
            (
                (r.depth_bias as f32).to_bits(),
                r.depth_bias_clamp.to_bits(),
                r.slope_scaled_depth_bias.to_bits(),
            )
        });
    let raster = Raster {
        cull: match r.cull_mode {
            1 => vk::CullModeFlags::NONE,
            2 => vk::CullModeFlags::FRONT,
            3 => vk::CullModeFlags::BACK,
            v => return unknown("cull mode", v),
        },
        front_ccw: r.front_counter_clockwise != 0,
        fill_wireframe: match r.fill_mode {
            2 => true,
            3 => false,
            v => return unknown("fill mode", v),
        },
        // AMD blocker 2: a constant bias in D24's units on a D24S8 target
        // made as D32S8 (`shader::pipeline::depth_bias_constant`); never on a
        // card with D24S8.
        depth_bias_d24: bias.is_some() && victory_vk::fmt::emulated_d24(bound.depth, depth_format),
        depth_bias: bias,
        depth_clip: r.depth_clip != 0,
        conservative: r.conservative != 0,
    };
    let d = &state.depth;
    // r1z2 A/B (run 1153): `VICTORY_VK_DEPTH_TEST=0` turns the depth, stencil
    // and depth-bounds tests off in every pipeline (a diagnostic: a picture
    // that comes back with it says a test rejects the draws).
    let tests = depth_tests_on();
    let depth_on = tests && d.depth_enable != 0 && depth_format != vk::Format::UNDEFINED;
    let stencil_on = tests && d.stencil_enable != 0 && stencil_format != vk::Format::UNDEFINED;
    let depth_stencil = DepthStencil {
        depth_test: depth_on,
        depth_write: depth_on && d.depth_write_mask != 0,
        depth_compare: if depth_on {
            compare_op(d.depth_func)?
        } else {
            vk::CompareOp::ALWAYS
        },
        depth_bounds_test: tests && state.depth_bounds && depth_format != vk::Format::UNDEFINED,
        stencil: if stencil_on {
            Some((stencil_face(&d.front)?, stencil_face(&d.back)?))
        } else {
            None
        },
        stencil_read_mask: if stencil_on {
            d.stencil_read_mask
        } else {
            0xff
        },
        stencil_write_mask: if stencil_on {
            d.stencil_write_mask
        } else {
            0xff
        },
    };
    let (topology_class, rect_list) = topology_class(state.topology)?;
    let rect_list = rect_list || bound.ia_rects;
    Ok(GraphicsKey {
        stages,
        color_formats,
        depth_format,
        stencil_format,
        samples: vk::SampleCountFlags::from_raw(bound.samples),
        sample_mask: state.sample_mask,
        blend,
        alpha_to_coverage: state.blend.alpha_to_coverage != 0,
        raster,
        depth_stencil,
        vertex_input: vertex_input(&state.inputs, locations)?,
        topology_class,
        strip_cut: state.strip_cut != 0,
        rect_list,
    })
}

/// Whether pipelines keep their depth, stencil and depth-bounds tests (r1z2;
/// `VICTORY_VK_DEPTH_TEST=0`: off, a diagnostic A/B).
fn depth_tests_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("VICTORY_VK_DEPTH_TEST").map_or(true, |v| v != "0");
        if !on {
            tracing::warn!("vk: VICTORY_VK_DEPTH_TEST=0: every pipeline's depth, stencil and depth-bounds tests are off (a diagnostic)");
        }
        on
    })
}

/// The vertex shader's input location of each input element: the register
/// its input signature (`ISG1` of the translated DXIL) gives the semantic
/// the element names, else the element's position.
pub(crate) fn locations(vs_dxil: Option<&[u8]>, inputs: &[InputElement]) -> Vec<u32> {
    locations_of(&vs_dxil.map(signature_inputs).unwrap_or_default(), inputs)
}

/// [`locations`] from the vertex shader's input signature
/// ([`signature_inputs`]).
pub(crate) fn locations_of(sig: &[(String, u32, u32)], inputs: &[InputElement]) -> Vec<u32> {
    inputs
        .iter()
        .enumerate()
        .map(|(i, e)| {
            let name = String::from_utf8_lossy(&e.name);
            sig.iter()
                .find(|(n, index, _)| *index == e.index && n.eq_ignore_ascii_case(&name))
                .map_or(i as u32, |&(_, _, register)| register)
        })
        .collect()
}

/// `(semantic name, index, register)` of the arbitrary-semantic rows of a
/// DXIL container's `ISG1` (32-byte rows after an 8-byte header, names
/// by offset from the start of the part).
pub(crate) fn signature_inputs(dxil: &[u8]) -> Vec<(String, u32, u32)> {
    let Ok(c) = Container::parse(dxil) else {
        return Vec::new();
    };
    let Some(part) = c.part(FourCC::ISG1) else {
        return Vec::new();
    };
    let d = part.data;
    let word = |at: usize| {
        d.get(at..at + 4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    };
    let Some(count) = word(0) else {
        return Vec::new();
    };
    (0..count as usize)
        .filter_map(|i| {
            let row = 8 + 32 * i;
            let (offset, index, system, register) = (
                word(row + 4)?,
                word(row + 8)?,
                word(row + 12)?,
                word(row + 20)?,
            );
            if system != 0 || register == u32::MAX {
                return None;
            }
            let tail = d.get(offset as usize..)?;
            let name = tail.split(|&b| b == 0).next()?;
            Some((String::from_utf8_lossy(name).into_owned(), index, register))
        })
        .collect()
}

/// An immediate sampler (decoded as a D3D12 static sampler description) as a
/// Vulkan sampler: the filter's bits are D3D12's (bit 0 mip, bit 2 mag, bit 4
/// min linear, bit 6 anisotropic, bits 7-8 reduction: 1 comparison, 2
/// minimum, 3 maximum).
pub(crate) fn sampler_desc(s: &StaticSampler) -> Result<SamplerDesc, Why> {
    // P3b (vk-lead 12-02): the one D3D12 sampler mapping is vkdesc's.
    crate::vkdesc::static_sampler_desc(s)
}

// --- the PSO -----------------------------------------------------------------------------------

/// One stage, translated for its place in the push block.
#[derive(Clone)]
pub(crate) struct Prepared {
    pub(crate) stage: Stage,
    /// Its words, held only while in use (`VICTORY_VK_SPIRV_DROP`).
    pub(crate) spirv: Kept,
    pub(crate) root: RootLayout,
    /// The translation cache's key of the program: the stage's entry in a
    /// `GraphicsKey`.
    pub(crate) hash: [u8; 32],
}

/// What a vk PSO is.
pub(crate) enum Kind {
    /// A compute pipeline, asked of the compile pool at create (its ticket
    /// and the root layout it was translated with).
    Compute(Ticket, RootLayout),
    /// A graphics PSO: pipelines are made at first use ([`graphics`]).
    Graphics(Box<GraphicsPso>),
    /// No vk pipeline can be made, and why.
    Refused(Why),
}

/// A graphics PSO's programs and state.
pub(crate) struct GraphicsPso {
    /// The stream's state; `None` for a plain description, which carries none.
    state: Option<PsoState>,
    /// The vertex (or mesh) stage, then pixel, then geometry.
    stages: Vec<Prepared>,
    /// Their translations, for the rectangle geometry stage.
    #[allow(dead_code)]
    translated: Vec<Arc<Translated>>,
    /// The vertex shader's location of each input element.
    locations: Vec<u32>,
    /// The rectangle list's geometry stage, made on the first draw that needs it.
    rect_gs: OnceLock<Result<Prepared, Why>>,
    /// The ticket of each distinct set of bound formats.
    tickets: Mutex<HashMap<Bound, Ticket>>,
    /// H23: the last pair of `tickets` handed out, read with no lock.
    recent: RecentTicket,
    /// Requests made of the compile pool (tickets are cached, not asked twice).
    asks: AtomicU64,
    /// The title's shaders, for `victory warm --vk`'s records.
    shaders: Vec<Arc<Shader>>,
}

/// A title pipeline's vk side.
pub(crate) struct VkPso {
    b: &'static Backend,
    pub(crate) kind: Kind,
    /// A dispatch with it was noted ([`VkPso::note_dispatch`]).
    dispatched: std::sync::atomic::AtomicBool,
}

impl VkPso {
    /// Its graphics half and the state it was made with; `Err` says why it
    /// has no graphics pipeline.
    fn drawable(&self) -> Result<(&GraphicsPso, &PsoState), Why> {
        let g = match &self.kind {
            Kind::Graphics(g) => g,
            Kind::Refused(why) => return Err(why.clone()),
            Kind::Compute(..) => return Err("a compute pipeline".into()),
        };
        match &g.state {
            Some(state) => Ok((g, state)),
            None => Err("graphics state not kept (plain description)".into()),
        }
    }

    /// The compile pool's ticket of a compute PSO.
    pub(crate) fn compute_ticket(&self) -> Option<Ticket> {
        match self.kind {
            Kind::Compute(t, _) => Some(t),
            _ => None,
        }
    }

    /// A dispatch with this compute PSO is recorded: its shader `cs` goes on
    /// the list of those the title uses, once.
    pub(crate) fn note_dispatch(&self, cs: &Shader) {
        use std::sync::atomic::Ordering::Relaxed;
        if !self.dispatched.load(Relaxed) && !self.dispatched.swap(true, Relaxed) {
            #[cfg(windows)]
            crate::pipeline::vk_warm::note_dispatched(cs);
        }
    }

    /// The root layout a compute PSO was translated with.
    pub(crate) fn compute_root(&self) -> Option<&RootLayout> {
        match &self.kind {
            Kind::Compute(_, root) => Some(root),
            _ => None,
        }
    }

    /// Why no pipeline can be made of it.
    pub(crate) fn refused(&self) -> Option<&str> {
        match &self.kind {
            Kind::Refused(why) => Some(why),
            _ => None,
        }
    }

    /// The translated stages of a graphics PSO.
    pub(crate) fn stages(&self) -> &[Prepared] {
        match &self.kind {
            Kind::Graphics(g) => &g.stages,
            _ => &[],
        }
    }

    /// The state of a graphics PSO.
    pub(crate) fn state(&self) -> Option<&PsoState> {
        match &self.kind {
            Kind::Graphics(g) => g.state.as_ref(),
            _ => None,
        }
    }

    /// How many times the compile pool was asked for a graphics pipeline.
    pub(crate) fn pool_asks(&self) -> u64 {
        match &self.kind {
            Kind::Graphics(g) => g.asks.load(Ordering::Relaxed),
            _ => 0,
        }
    }

    /// The backend's compile pool (to wait for a ticket on).
    pub(crate) fn backend(&self) -> &'static Backend {
        self.b
    }
}

/// Logs a refusal, the first few times.
fn refuse(why: Why, shaders: &[Arc<Shader>]) -> Kind {
    static SEEN: AtomicU64 = AtomicU64::new(0);
    if SEEN.fetch_add(1, Ordering::Relaxed) < 16 {
        tracing::warn!(?shaders, %why, "vk: no pipeline for this PSO (logged for the first 16)");
    }
    Kind::Refused(why)
}

fn stage_of(name: &str) -> Option<Stage> {
    Some(match name {
        "vertex" => Stage::Vertex,
        "pixel" => Stage::Pixel,
        "geometry" => Stage::Geometry,
        "mesh" => Stage::Mesh,
        "compute" => Stage::Compute,
        _ => return None,
    })
}

/// The sampler-heap slot of each of a shader's immediate samplers
/// (`(register s<n>, slot)`).
fn static_samplers(
    b: &Backend,
    host: &victory_shader::emit::HostShader,
) -> Result<Vec<(u32, u32)>, Why> {
    host.static_samplers
        .iter()
        .enumerate()
        .map(|(n, s)| {
            let desc = sampler_desc(s)?;
            let slot = b
                .samplers
                .static_slot(&b.dev, &b.views, &desc)
                .map_err(|e| format!("static sampler s{n}: {e}"))?;
            Ok((n as u32, slot))
        })
        .collect()
}

/// Stage 4A: how many programs the direct emitter has made (the progress line).
static DIRECT_SPIRV_OK: AtomicU64 = AtomicU64::new(0);

/// Wave 30: the push block's bytes (`victory_vk`'s `MAX_PUSH`, the layouts'
/// limit): a stage part with its room words must end inside it.
const PUSH_BLOCK_BYTES: u32 = 256;
/// Wave 30: stages translated with room-checked root views, and stages that
/// kept their bounded views (D3) because their part would not fit or the
/// emitter could not make them so (the `vk w30 rec (10 s)` line).
pub(crate) static W30_STAGES: AtomicU64 = AtomicU64::new(0);
pub(crate) static W30_FALLBACKS: AtomicU64 = AtomicU64::new(0);

fn root_to_spirv_layout(root: &RootLayout) -> victory_shader::emit_spirv::SpirvLayout {
    use victory_shader::emit_spirv::{SpirvLayout, SpirvRootViewKind};
    use victory_vk::shader::layout::RootViewKind;
    SpirvLayout {
        user_data_words: root.user_data_words,
        root_views: root
            .root_views
            .iter()
            .map(|&(reg, kind)| {
                let k = match kind {
                    RootViewKind::Cbv => SpirvRootViewKind::Cbv,
                    RootViewKind::Srv => SpirvRootViewKind::Srv,
                    RootViewKind::Uav => SpirvRootViewKind::Uav,
                };
                (reg, k)
            })
            .collect(),
        push_base: root.push_base,
        static_samplers: root.static_samplers.clone(),
        bounded: root.bounded,
        bda_rooms: root.room_views(),
        image_binding: if victory_vk::desc::image_array() {
            victory_vk::desc::IMAGE_BINDING
        } else {
            0
        },
        texel_binding: if victory_vk::desc::texel_array() {
            victory_vk::desc::TEXEL_BINDING
        } else {
            0
        },
        cbv_ssbo: victory_vk::desc::cbv_ssbo(),
        root_cbv_a16: victory_vk::desc::root_cbv_a16(),
        cbv_vec4: victory_vk::desc::heap_cbv_vec4(),
        view_heap_limit: victory_vk::desc::NULL_VIEW_SLOT,
    }
}

#[cfg(test)]
mod test_spirv;

/// What a stage's SPIR-V is made from.
#[derive(Clone, Copy)]
enum Source<'a> {
    /// A title program: its console container, which the direct emitter reads,
    /// and its host DXIL, which only keys the translation cache (the key is
    /// the one the dxil-spirv route used, so the warm cache stays valid).
    /// `program`: the key's program part when the DXIL's bytes were let go
    /// (`VICTORY_VK_DXIL_DROP`; `dxil` is empty then).
    Title {
        container: &'a [u8],
        dxil: &'a [u8],
        program: Option<&'a victory_vk::shader::cache::KeyProgram>,
    },
    /// The rectangle stage of the vertex shader's and, if there is one, the
    /// pixel shader's host DXIL (`victory_shader::emit::rect_list_gs_spirv`).
    Rect { vs: &'a [u8], ps: Option<&'a [u8]> },
}

/// The program bytes the translation-cache key of a rectangle stage hashes:
/// the stage is made from those two programs and nothing else.
fn rect_key_program(vs: &[u8], ps: Option<&[u8]>) -> Vec<u8> {
    let mut out = b"rect-list-gs-spv/1".to_vec();
    out.extend_from_slice(&(vs.len() as u64).to_le_bytes());
    out.extend_from_slice(vs);
    match ps {
        Some(ps) => {
            out.push(1);
            out.extend_from_slice(&(ps.len() as u64).to_le_bytes());
            out.extend_from_slice(ps);
        }
        None => out.push(0),
    }
    out
}

/// The `option` part of the revision the dxil-spirv route keyed its
/// translations with (`VICTORY_VK_DXS_EXTRA`'s default: invariant position,
/// 32-bit SSBO offsets, conservative vectorisation). Kept as it was so the
/// SPIR-V cache made by the direct emitter (`C:/victory-cache/vk-w21a-fctrl`
/// and its kin) still hits; the emitter has these behaviours built in.
const LEGACY_OPTIONS_KEY: &str = "extra=19,52,56";

/// This thread's time in the translator's parts since it was last asked
/// (`victory_shader::phase`), in words for the time lines.
pub(crate) fn phases_said() -> String {
    let (ns, lowered) = victory_shader::phase::take();
    let mut out = format!("lowered={lowered}");
    for (name, ns) in victory_shader::phase::NAMES.iter().zip(ns) {
        if ns > 0 {
            out.push_str(&format!(" {name}={:.2}", ns as f64 / 1e6));
        }
    }
    out
}

/// [`revision`] without the emitter's options: what `victory warm`'s stamp
/// (`pipeline::warm_stamp`) compares, with no backend made. The options
/// part is not: its float controls come from the device
/// (`emit_spirv::options::module_float_controls`), and `revision` keeps the
/// first value it is asked for, so asking before the backend would key
/// every translation wrongly. The stamp's switches and card stand for it.
pub fn revision_base() -> String {
    format!("{CONVERTER_REV} {LEGACY_OPTIONS_KEY} direct-spv-v12")
}

/// The translation cache's revision string: [`CONVERTER_REV`], the legacy
/// options key, then the direct emitter's own revision. Character for character what the
/// cache was made with (the BDA-records mode's ` bda-rec-v2` segment is gone with the mode).
fn revision() -> &'static str {
    static REV: OnceLock<String> = OnceLock::new();
    REV.get_or_init(|| {
        format!(
            "{}{}",
            revision_base(),
            // T3.4 P2/P3/P4 (empty with them off)
            victory_shader::emit_spirv::options::options_key()
        )
    })
}

/// [`revision`] for mesh stages translated with `VICTORY_SHADER_MESH_HOIST`
/// on: only their entries are made again.
fn mesh_revision() -> &'static str {
    static REV: OnceLock<String> = OnceLock::new();
    REV.get_or_init(|| format!("{}{}", revision(), victory_vk::shader::mesh_hoist::KEY_SALT))
}

/// Mesh programs translated since the start, those the placement changed,
/// their stores placed and left.
static MESH_HOIST: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// A mesh stage's SPIR-V with its output stores placed early (as it was when
/// nothing could move). Logged for the first one and every 50th.
fn mesh_hoist(words: Vec<u32>) -> Vec<u32> {
    let t = times::Began::now();
    let placed = victory_vk::shader::mesh_hoist::place(&words);
    times::note(Work::Rewrite, t, &"mesh", words.len(), String::new);
    let n = MESH_HOIST[0].fetch_add(1, Ordering::Relaxed) + 1;
    let out = match placed {
        Some((out, s)) => {
            MESH_HOIST[1].fetch_add(1, Ordering::Relaxed);
            MESH_HOIST[2].fetch_add(u64::from(s.stores), Ordering::Relaxed);
            MESH_HOIST[3].fetch_add(u64::from(s.kept), Ordering::Relaxed);
            out
        }
        None => words,
    };
    if n == 1 || n.is_multiple_of(50) {
        tracing::info!(
            programs = n,
            changed = MESH_HOIST[1].load(Ordering::Relaxed),
            stores_placed = MESH_HOIST[2].load(Ordering::Relaxed),
            stores_left = MESH_HOIST[3].load(Ordering::Relaxed),
            last_us = t.elapsed().as_micros() as u64,
            "vk mesh hoist (VICTORY_SHADER_MESH_HOIST=0 off): mesh output stores placed where their values are made"
        );
    }
    out
}

/// [`revision`] or [`mesh_revision`] with `guard_simplify::KEY_SALT`: the
/// key of a stage the guard-tree pass rewrote (and, with no SPIR-V, the
/// mark that the pass left that stage as it was).
fn guard_revision(mesh: bool) -> &'static str {
    use victory_vk::shader::guard_simplify::KEY_SALT;
    static REV: OnceLock<String> = OnceLock::new();
    static MESH: OnceLock<String> = OnceLock::new();
    if mesh {
        MESH.get_or_init(|| format!("{}{KEY_SALT}", mesh_revision()))
    } else {
        REV.get_or_init(|| format!("{}{KEY_SALT}", revision()))
    }
}

/// Stages the guard-tree pass looked at (past its gate), those it changed,
/// their bool tree nodes before and after, the pass runs made (not read
/// from the cache) and their microseconds.
static GUARD: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// `s` with its guard trees simplified (`victory_vk::shader::guard_simplify`)
/// and the key it goes by when the pass changed it, else `s` itself and
/// `None`. A stage the gate lets in is looked up under `salted()`: the
/// cache keeps its rewrite there, or an entry with no words when the pass
/// left it as it was, so the pass runs once per stage. Logged for the first
/// run and every 50th.
fn guard_simplify(
    b: &Backend,
    s: Spirv,
    salted: impl FnOnce() -> Key,
) -> (Spirv, Option<[u8; 32]>) {
    use victory_vk::shader::guard_simplify as gs;
    if !gs::gated(&s.words) {
        return (s, None);
    }
    GUARD[0].fetch_add(1, Ordering::Relaxed);
    let key = salted();
    if let Some(hit) = b.cache.get(&key) {
        if hit.words.is_empty() {
            return (s, None);
        }
        GUARD[1].fetch_add(1, Ordering::Relaxed);
        return (hit, Some(key.0));
    }
    let t = times::Began::now();
    let made = gs::simplify(&s.words);
    times::note(Work::Rewrite, t, &"guards", s.words.len(), String::new);
    let us = t.elapsed().as_micros() as u64;
    let n = GUARD[4].fetch_add(1, Ordering::Relaxed) + 1;
    GUARD[5].fetch_add(us, Ordering::Relaxed);
    let (out, stored, key_out) = match made {
        Some((words, st)) => {
            GUARD[1].fetch_add(1, Ordering::Relaxed);
            GUARD[2].fetch_add(u64::from(st.nodes_before), Ordering::Relaxed);
            GUARD[3].fetch_add(u64::from(st.nodes_after), Ordering::Relaxed);
            let out = Spirv {
                words,
                wave_size: s.wave_size,
            };
            (out, None, Some(key.0))
        }
        None => {
            let mark = Spirv {
                words: Vec::new(),
                wave_size: s.wave_size,
            };
            (s, Some(mark), None)
        }
    };
    if let Err(e) = b.cache.put(&key, stored.as_ref().unwrap_or(&out)) {
        tracing::debug!(error = %e, "vk: guard-simplified translation not cached");
    }
    if n == 1 || n.is_multiple_of(50) {
        tracing::info!(
            runs = n,
            gated = GUARD[0].load(Ordering::Relaxed),
            changed = GUARD[1].load(Ordering::Relaxed),
            nodes_before = GUARD[2].load(Ordering::Relaxed),
            nodes_after = GUARD[3].load(Ordering::Relaxed),
            total_us = GUARD[5].load(Ordering::Relaxed),
            last_us = us,
            "vk guard simplify (VICTORY_SHADER_GUARD_SIMPLIFY=0 off): bool guard trees rewritten smaller"
        );
    }
    (out, key_out)
}

/// SPIR-V for one stage from the direct emitter (`victory-shader`'s
/// `emit_spirv`; the only route since stage 1 of the 12-11 cleanup removed
/// dxil-spirv): deduplicated in memory by `Key` (Wave 47: reclaims ~3+ GiB of
/// duplicate `Spirv` bytecode across pipelines sharing the same shader
/// stage), else from the translation cache, else made and stored. The `Key`
/// is the program's hash. A program the emitter cannot make is refused, with
/// the reason in words.
fn convert(
    b: &Backend,
    source: Source<'_>,
    stage: Stage,
    root: &RootLayout,
) -> Result<(Arc<Spirv>, [u8; 32]), Why> {
    use std::sync::{LazyLock, Weak};
    static TARGET: OnceLock<Target> = OnceLock::new();
    // The device facts of M0 (the target's defaults); vk-lead owns the
    // device-derived target (none in the backend yet).
    let target = TARGET.get_or_init(Target::default);
    // `VICTORY_SHADER_MESH_HOIST` (on by default): mesh stages get their
    // output stores placed early (`victory_vk::shader::mesh_hoist`), keyed
    // apart; every other stage keeps its key and its SPIR-V.
    let hoist = stage == Stage::Mesh && victory_vk::shader::mesh_hoist::enabled();
    let rev = if hoist { mesh_revision() } else { revision() };
    // `VICTORY_SHADER_GUARD_SIMPLIFY` (on by default): a stage with bloated
    // guard trees is rewritten after the cache (`guard_simplify`); only a
    // stage it changes goes by another key, and the cache keeps the
    // emitter's SPIR-V under this one.
    let simplify = victory_vk::shader::guard_simplify::enabled();
    let key_of = |rev: &str| match source {
        Source::Title {
            program: Some(program),
            ..
        } => Key::of_program(program, stage, root, target, rev),
        Source::Title { dxil, .. } => Key::new(dxil, stage, root, target, rev),
        Source::Rect { vs, ps } => Key::new(&rect_key_program(vs, ps), stage, root, target, rev),
    };
    // The emitter's key to the stage and the key it goes by.
    type Interned = HashMap<[u8; 32], (Weak<Spirv>, [u8; 32])>;
    static INTERN: LazyLock<Mutex<Interned>> = LazyLock::new(|| Mutex::new(HashMap::new()));
    let key = key_of(rev);
    if let Some((hit, k)) = INTERN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&key.0)
        .and_then(|(w, k)| Some((w.upgrade()?, *k)))
    {
        return Ok((hit, k));
    }
    let s = if let Some(s) = b.cache.get(&key) {
        s
    } else {
        static FAILED: AtomicU64 = AtomicU64::new(0);
        let layout = root_to_spirv_layout(root);
        // Tests only: a fixture program (dxc DXIL under a stand-in container).
        #[cfg(test)]
        let fixture = match &source {
            Source::Title { dxil, .. } => test_spirv::get(dxil, stage, root, target),
            Source::Rect { .. } => None,
        };
        #[cfg(not(test))]
        let fixture: Option<(Vec<u32>, Option<u32>)> = None;
        let (t, _) = (times::Began::now(), victory_shader::phase::take());
        let made = match (fixture, source) {
            (Some(f), _) => Ok(f),
            (None, Source::Title { container, .. }) => {
                victory_shader::emit_spirv::translate_spirv(container, &layout)
                    .map(|(words, wave)| (if hoist { mesh_hoist(words) } else { words }, wave))
            }
            (None, Source::Rect { vs, ps }) => {
                victory_shader::emit::rect_list_gs_spirv(vs, ps, &layout)
            }
        };
        times::note(
            Work::Spirv,
            t,
            &format_args!("{stage:?}"),
            made.as_ref().map_or(0, |m| m.0.len()),
            phases_said,
        );
        let (words, wave_size) = match made {
            Ok(m) => m,
            Err(e) => {
                let n = FAILED.fetch_add(1, Ordering::Relaxed) + 1;
                if n <= 25 {
                    tracing::warn!(?stage, failed = n, err = %e, "vk: direct SPIR-V failed: pipeline refused");
                }
                return Err(format!("{stage:?} does not convert: {e}"));
            }
        };
        let ok = DIRECT_SPIRV_OK.fetch_add(1, Ordering::Relaxed) + 1;
        if ok == 1 || ok.is_multiple_of(200) {
            tracing::info!(direct_ok = ok, "vk: direct SPIR-V progress");
        }
        let s = Spirv {
            words,
            wave_size: wave_size.unwrap_or(0),
        };
        let t = times::Began::now();
        if let Err(e) = b.cache.put(&key, &s) {
            tracing::debug!(error = %e, "vk: translation not cached");
        }
        times::note(Work::Cache, t, &"put", s.words.len(), String::new);
        s
    };
    let (s, simplified) = if simplify {
        guard_simplify(b, s, || key_of(guard_revision(hoist)))
    } else {
        (s, None)
    };
    let final_key = simplified.unwrap_or(key.0);
    let mut map = INTERN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((hit, k)) = map.get(&key.0).and_then(|(w, k)| Some((w.upgrade()?, *k))) {
        return Ok((hit, k));
    }
    let arc = Arc::new(s);
    map.insert(key.0, (Arc::downgrade(&arc), final_key));
    drop(map);
    // `VICTORY_VK_SPIRV_DROP`: these words are the cache's entry
    // `final_key` (a hit, or stored just now): a holder may let them go and
    // read them again. Not when the entry is not there (a failed write).
    let entry = Key(final_key);
    if victory_vk::shader::keep::on() && b.cache.has(&entry) {
        victory_vk::shader::keep::set_origin(&arc, &b.cache, entry);
    }
    Ok((arc, final_key))
}

/// Shader lab diagnostics (measurement only, both unset in normal runs):
/// - `VICTORY_VK_SPV_DUMP=<dir>` writes each stage's SPIR-V as the pipeline
///   gets it to `<dir>/<hash>.<stage>.spv` (once), with the program's name in
///   `<hash>.<stage>.txt`;
/// - `VICTORY_VK_SPV_REPLACE=<dir>` uses `<dir>/<hash>.<stage>.spv` in the
///   stage's place when that file exists (same interface, other code), under
///   a key of its own, so card time can be compared in the real frame.
fn spv_lab(
    shader: &Shader,
    stage: Stage,
    spirv: Arc<Spirv>,
    hash: [u8; 32],
) -> (Arc<Spirv>, [u8; 32]) {
    static DIRS: OnceLock<(Option<std::path::PathBuf>, Option<std::path::PathBuf>)> =
        OnceLock::new();
    let (dump, replace) = DIRS.get_or_init(|| {
        let dir = |name: &str| std::env::var_os(name).map(std::path::PathBuf::from);
        (dir("VICTORY_VK_SPV_DUMP"), dir("VICTORY_VK_SPV_REPLACE"))
    });
    if dump.is_none() && replace.is_none() {
        return (spirv, hash);
    }
    let name = format!("{}.{}", shader.hash, format!("{stage:?}").to_lowercase());
    if let Some(dir) = dump {
        let path = dir.join(format!("{name}.spv"));
        if !path.exists() {
            let _ = std::fs::create_dir_all(dir);
            let bytes: Vec<u8> = spirv.words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let _ = std::fs::write(&path, bytes);
            let _ = std::fs::write(
                dir.join(format!("{name}.txt")),
                format!(
                    "{}\nwave_size={}\n",
                    shader.program_name().unwrap_or_default(),
                    spirv.wave_size
                ),
            );
        }
    }
    let Some(dir) = replace else {
        return (spirv, hash);
    };
    let Ok(bytes) = std::fs::read(dir.join(format!("{name}.spv"))) else {
        return (spirv, hash);
    };
    if bytes.len() < 20 || bytes.len() % 4 != 0 || bytes[..4] != 0x0723_0203u32.to_le_bytes() {
        tracing::warn!(program = %name, "vk spv lab: a replacement is not SPIR-V, the stage's own is kept");
        return (spirv, hash);
    }
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    // The key of the replaced stage: the stage's own, mixed with the
    // replacement's words (FNV-1a, four lanes).
    let mut key = hash;
    for lane in 0..4usize {
        let mut h = 0xcbf2_9ce4_8422_2325u64 ^ (lane as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        for &b in &bytes {
            h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
        for (k, b) in key[lane * 8..lane * 8 + 8].iter_mut().zip(h.to_le_bytes()) {
            *k ^= b;
        }
    }
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Ordering::Relaxed) < 64 {
        tracing::info!(program = %name, words = words.len(), was = spirv.words.len(), "vk spv lab: a stage's SPIR-V replaced (VICTORY_VK_SPV_REPLACE)");
    }
    let made = Spirv {
        words,
        wave_size: spirv.wave_size,
    };
    (Arc::new(made), key)
}

/// One shader's stage, translated with its part of the push block at `base`.
fn prepare(
    b: &Backend,
    shader: &Shader,
    stage: Stage,
    base: u32,
) -> Result<(Prepared, Arc<Translated>), Why> {
    let Some(t) = shader.translated() else {
        return Err(format!(
            "{} {} does not translate",
            shader.stage, shader.hash
        ));
    };
    let host = &t.host;
    let mut root = RootLayout::for_title(
        &host.root_cbvs,
        &host.root_srvs,
        &host.root_uavs,
        host.user_data_dwords(),
        true,
    );
    root.push_base = base;
    root.static_samplers = static_samplers(b, host)?;
    let kept = shader.dxil_kept();
    let source = || Source::Title {
        container: &shader.container,
        dxil: &host.dxil,
        program: kept.map(|k| &k.program),
    };
    // Wave 30 (`VICTORY_VK_W30_BDA_ROOTS`, startup): the title's root
    // SRV/UAVs read through their push-block addresses with a room check
    // instead of set-2 descriptors (D3). A stage whose part would pass the
    // push block with the room words, or that the emitter cannot make so,
    // keeps its bounded views (D3, as before).
    let w30 = if b.heap.root_views.layout.sink != 0 {
        victory_vk::shader::layout::w30_bda_roots()
    } else {
        0
    };
    let mut rooms = root.clone();
    rooms.use_bda_rooms(w30);
    let (root, (spirv, hash)) = if rooms.room_views() == 0 {
        let made = convert(b, source(), stage, &root)?;
        (root, made)
    } else if rooms.push_base + rooms.push_bytes() > PUSH_BLOCK_BYTES {
        W30_FALLBACKS.fetch_add(1, Ordering::Relaxed);
        let made = convert(b, source(), stage, &root)?;
        (root, made)
    } else {
        match convert(b, source(), stage, &rooms) {
            Ok(made) => {
                W30_STAGES.fetch_add(1, Ordering::Relaxed);
                (rooms, made)
            }
            Err(e) => {
                let n = W30_FALLBACKS.fetch_add(1, Ordering::Relaxed) + 1;
                if n.is_power_of_two() {
                    tracing::warn!(shader = %shader.hash, error = %e, count = n, "vk W30: a stage keeps its bounded root views");
                }
                let made = convert(b, source(), stage, &root)?;
                (root, made)
            }
        }
    };
    let (spirv, hash) = spv_lab(shader, stage, spirv, hash);
    if times::logged() {
        times::line(format_args!(
            "program,{},{},{stage:?},{},{}",
            victory_vk::shader::pipeline::spirv_short(&spirv),
            shader.hash,
            spirv.words.len(),
            shader.program_name().unwrap_or_default()
        ));
    }
    // T3.4: names the program for `VICTORY_VK_PIPE_STATS_FILTER`.
    if victory_vk::shader::pipeline::stats::on() {
        let name = shader.program_name();
        victory_vk::shader::pipeline::stats::note_program(&spirv, name.as_deref(), &shader.hash);
    }
    // Main 12-03 (run 1186): compute SPIR-V of 175k-225k words took 1-5 s
    // each in the driver. Big ones are said (DXIL bytes beside SPIR-V
    // words) and, with `VICTORY_VK_DUMP_BIG=<dir>`, their DXIL and SPIR-V
    // written there (on this PC only).
    if spirv.words.len() >= 100_000 {
        tracing::info!(shader = %shader.hash, stage = shader.stage, dxil_bytes = kept.map_or(host.dxil.len(), |k| k.len), spirv_words = spirv.words.len(), "vk: a big shader");
        if let Some(dir) = std::env::var_os("VICTORY_VK_DUMP_BIG") {
            let dir = std::path::PathBuf::from(dir);
            let _ = std::fs::create_dir_all(&dir);
            if let Ok(dxil) = shader.dxil_bytes() {
                let _ = std::fs::write(dir.join(format!("{}.dxil", shader.hash)), &dxil);
            }
            let bytes: Vec<u8> = spirv.words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let _ = std::fs::write(dir.join(format!("{}.spv", shader.hash)), bytes);
        }
    }
    Ok((
        Prepared {
            stage,
            spirv: Kept::new(spirv),
            root,
            hash,
        },
        t.clone(),
    ))
}

/// The vk side of a new title pipeline of `shaders` (vertex or mesh, pixel,
/// geometry; or one compute shader) and, for a graphics pipeline made from a
/// stream, its `state`: `None` when this process is not on vk or the backend
/// was not made.
pub(crate) fn make(shaders: &[Arc<Shader>], state: Option<PsoState>) -> Option<VkPso> {
    let b = active()?;
    let kind = match shaders {
        [] => refuse("no shaders".into(), shaders),
        [cs] if cs.stage == "compute" => match prepare(b, cs, Stage::Compute, 0) {
            Ok((p, _)) => match p.spirv.get() {
                Ok(spirv) => {
                    #[cfg(windows)]
                    crate::pipeline::vk_warm::note_compute(shaders);
                    Kind::Compute(b.compile.compute(spirv, p.root.clone()), p.root)
                }
                Err(e) => refuse(e.to_string(), shaders),
            },
            Err(why) => refuse(why, shaders),
        },
        _ => match graphics_stages(b, shaders, state) {
            Ok(g) => {
                // The PSO book (`vk/vk-created.txt`): every graphics PSO
                // created, for `victory warm --all-graphics`. Formatted,
                // deduplicated and written on the recorder's thread.
                #[cfg(windows)]
                if let Some(state) = &g.state {
                    crate::pipeline::vk_warm::note_created(shaders, state);
                }
                Kind::Graphics(Box::new(g))
            }
            Err(why) => refuse(why, shaders),
        },
    };
    Some(VkPso {
        b,
        kind,
        dispatched: Default::default(),
    })
}

fn graphics_stages(
    b: &Backend,
    shaders: &[Arc<Shader>],
    state: Option<PsoState>,
) -> Result<GraphicsPso, Why> {
    let find = |name: &str| shaders.iter().find(|s| s.stage == name);
    if let Some(other) = shaders
        .iter()
        .find(|s| !matches!(s.stage, "vertex" | "pixel" | "geometry" | "mesh"))
    {
        return Err(format!(
            "only vertex, geometry, mesh and pixel stages are translated, not {}",
            other.stage
        ));
    }
    let (vertex, mesh, geometry) = (find("vertex"), find("mesh"), find("geometry"));
    if mesh.is_some() && geometry.is_some() {
        return Err("a geometry shader in a mesh pipeline".into());
    }
    if mesh.is_some() && vertex.is_some() {
        return Err("a mesh shader beside a vertex shader".into());
    }
    let Some(first) = mesh.or(vertex) else {
        return Err("no vertex or mesh shader".into());
    };
    if geometry.is_some() && state.as_ref().is_some_and(|s| s.topology == RECTANGLES) {
        return Err(WHY_RECT_TITLE_GS.into());
    }
    let order = [Some(first), find("pixel"), geometry];
    let mut stages = Vec::new();
    let mut translated = Vec::new();
    let mut base = 0;
    for shader in order.into_iter().flatten() {
        let stage = stage_of(shader.stage).ok_or("a stage that is not translated")?;
        let (p, t) = prepare(b, shader, stage, base)?;
        base = (base + p.root.push_bytes()).next_multiple_of(8);
        stages.push(p);
        translated.push(t);
    }
    let roots: Vec<_> = stages.iter().map(|p| (p.stage, &p.root)).collect();
    Layouts::plan(&roots).map_err(|e| e.to_string())?;
    let locations = match (&state, vertex) {
        (Some(s), Some(v)) => match v.dxil_kept() {
            Some(kept) => locations_of(&kept.inputs, &s.inputs),
            None => locations(Some(&translated[0].host.dxil), &s.inputs),
        },
        (Some(s), None) => locations(None, &s.inputs),
        _ => Vec::new(),
    };
    Ok(GraphicsPso {
        state,
        stages,
        translated,
        locations,
        rect_gs: OnceLock::new(),
        tickets: Mutex::new(HashMap::new()),
        recent: RecentTicket::default(),
        asks: AtomicU64::new(0),
        shaders: shaders.to_vec(),
    })
}

impl GraphicsPso {
    /// The rectangle list's geometry stage (victory-shader's `rect_list_gs`
    /// of the vertex and pixel programs), after the other stages' parts of the
    /// push block.
    fn rect_stage(&self, b: &Backend) -> &Result<Prepared, Why> {
        self.rect_gs.get_or_init(|| {
            // The stages' DXIL (`VICTORY_VK_DXIL_DROP`: read from the shader
            // cache again; the stages are in `graphics_stages`' order).
            let stage_dxil = |want: &[&str]| {
                self.shaders
                    .iter()
                    .find(|s| want.contains(&s.stage))
                    .map(|s| s.dxil_bytes())
                    .transpose()
            };
            let vs = stage_dxil(&["mesh", "vertex"])?.ok_or("no vertex shader")?;
            let ps = stage_dxil(&["pixel"])?;
            let ps = ps.as_deref();
            let base = self
                .stages
                .iter()
                .map(|p| p.root.push_base + p.root.push_bytes())
                .max()
                .unwrap_or(0)
                .next_multiple_of(8);
            let mut root = RootLayout::for_title(&[], &[], &[], 0, true);
            root.push_base = base;
            // Built straight to SPIR-V; a stage that cannot be made says why.
            let source = Source::Rect { vs: &vs, ps };
            let (spirv, hash) = convert(b, source, Stage::Geometry, &root)
                .map_err(|e| format!("{WHY_RECT_NO_STAGE}: {e}"))?;
            Ok(Prepared {
                stage: Stage::Geometry,
                spirv: Kept::new(spirv),
                root,
                hash,
            })
        })
    }

    /// The programs (with their root layouts) and the stages' keys of a
    /// pipeline of this PSO, with the rectangle stage when `rects`.
    #[allow(clippy::type_complexity)]
    fn programs(
        &self,
        b: &Backend,
        rects: bool,
    ) -> Result<(Vec<(Stage, Arc<Spirv>, RootLayout)>, Vec<(Stage, [u8; 32])>), Why> {
        let words = |p: &Prepared| p.spirv.get().map_err(|e| e.to_string());
        let mut programs: Vec<(Stage, Arc<Spirv>, RootLayout)> = self
            .stages
            .iter()
            .map(|p| Ok((p.stage, words(p)?, p.root.clone())))
            .collect::<Result<_, Why>>()?;
        let mut stages: Vec<_> = self.stages.iter().map(|p| (p.stage, p.hash)).collect();
        if rects {
            // A title geometry shader and a rectangle draw into a pipeline of
            // another topology type (a type-19 one is refused when it is made).
            if self.stages.iter().any(|p| p.stage == Stage::Geometry) {
                return Err(WHY_RECT_TITLE_GS.into());
            }
            match self.rect_stage(b) {
                Ok(p) => {
                    programs.push((p.stage, words(p)?, p.root.clone()));
                    stages.push((p.stage, p.hash));
                }
                Err(why) => return Err(why.clone()),
            }
        }
        Ok((programs, stages))
    }
}

/// Why a warm did not make a pipeline.
#[derive(Debug)]
pub(crate) enum NotWarmed {
    /// The PSO has none (a program that does not translate, state Vulkan
    /// has no word for).
    Refused(Why),
    /// The driver (or the card) would not make it.
    Failed(String),
}

/// `victory warm`: the compute pipeline of `shaders` ([`make`]'s for the same
/// program) made into the driver's cache on this thread, and let go.
pub(crate) fn warm_compute(shaders: &[Arc<Shader>]) -> Result<Warmed, NotWarmed> {
    let (Some(b), [cs]) = (active(), shaders) else {
        return Err(NotWarmed::Refused("no backend, or not one shader".into()));
    };
    let (p, _) = prepare(b, cs, Stage::Compute, 0).map_err(NotWarmed::Refused)?;
    let failed = |e: victory_vk::error::Error| NotWarmed::Failed(e.to_string());
    let spirv = p.spirv.get().map_err(failed)?;
    #[cfg(windows)]
    crate::pipeline::vk_warm::note_compute(shaders);
    b.compile.warm_compute(&spirv, &p.root).map_err(failed)
}

/// `victory warm`: the whole pipeline of graphics PSO `pso` as a [`graphics`]
/// call with the same arguments asks for it, made into the driver's cache on
/// this thread, and let go.
pub(crate) fn warm_graphics(
    pso: &VkPso,
    colors: &[u32],
    depth: u32,
    samples: u32,
    ia_rects: bool,
) -> Result<Warmed, NotWarmed> {
    let (g, state) = pso.drawable().map_err(NotWarmed::Refused)?;
    let (key, programs) = key_and_programs(pso.b, g, state, colors, depth, samples, ia_rects)
        .map_err(NotWarmed::Refused)?;
    let made = pso
        .b
        .compile
        .warm_graphics(&key, &programs)
        .map_err(|e| NotWarmed::Failed(e.to_string()))?;
    #[cfg(windows)]
    crate::pipeline::vk_warm::note_graphics(&g.shaders, state, colors, depth, samples, ia_rects);
    Ok(made)
}

/// Full precompile (`victory warm`): primes the format-free shader libraries
/// (`CompilePool::prime_graphics_libs`) of graphics PSO `pso`, a PSO-book
/// record (`p`: no draw seen): with the depth format and sample count the PSO
/// declares, no colour targets (they key nothing the shader libraries hold,
/// and an unknown one would refuse the record), and the rectangle list only
/// for a type-19 PSO. `Err` says why the PSO has no pipeline.
pub(crate) fn prime_declared(pso: &VkPso) -> Result<PrimeReport, Why> {
    let (g, state) = pso.drawable()?;
    let (depth, samples) = (state.depth_format, state.sample_count);
    let (key, programs) = key_and_programs(pso.b, g, state, &[], depth, samples, false)?;
    pso.b
        .compile
        .prime_graphics_libs(&key, &programs)
        .map_err(|e| e.to_string())
}

/// The key and the programs of graphics PSO `g` (its `state`) drawn as a
/// [`graphics`] call with the same arguments draws it.
#[allow(clippy::type_complexity)]
fn key_and_programs(
    b: &Backend,
    g: &GraphicsPso,
    state: &PsoState,
    colors: &[u32],
    depth: u32,
    samples: u32,
    ia_rects: bool,
) -> Result<(GraphicsKey, Vec<(Stage, Arc<Spirv>, RootLayout)>), Why> {
    let rects = state.topology == RECTANGLES || ia_rects;
    let bound = Bound::new(colors, depth, samples).with_rects(rects);
    let (programs, stages) = g.programs(b, rects)?;
    let key = key_of(state, &bound, stages, &g.locations)?;
    Ok((key, programs))
}

/// The compile pool's ticket for graphics PSO `pso` drawn into `colors` (the
/// bound format of each render target slot, 0 for none), `depth` (0 for none)
/// with `samples`: made once per distinct set, then the cached ticket (the
/// P5 recorder asks at the draw). `Err` says why this PSO has no pipeline.
///
/// `ia_rects`: the draw's input assembler topology is the console's rectangle
/// list (r1z4). The pipeline then has the rectangle geometry stage whatever
/// topology type it declares; a set with and a set without are two pipelines.
pub(crate) fn graphics(
    pso: &VkPso,
    colors: &[u32],
    depth: u32,
    samples: u32,
    ia_rects: bool,
) -> Result<Ticket, Why> {
    let (g, state) = pso.drawable()?;
    let rects = state.topology == RECTANGLES || ia_rects;
    // H23: the PSO's last pair, read with no lock (`RecentTicket`).
    let opt = rec_opt_on();
    let words = Bound::key_words(colors, depth, samples, rects);
    if opt && let Some(t) = g.recent.get(&words) {
        return Ok(t);
    }
    let bound = Bound::new(colors, depth, samples).with_rects(rects);
    let mut tickets = lock(&g.tickets);
    if let Some(&t) = tickets.get(&bound) {
        if opt {
            g.recent.put(&words, t);
        }
        return Ok(t);
    }
    let (programs, stages) = g.programs(pso.b, rects)?;
    let key = key_of(state, &bound, stages, &g.locations)?;
    let t = pso.b.compile.graphics(&key, programs);
    g.asks.fetch_add(1, Ordering::Relaxed);
    tickets.insert(bound, t);
    if opt {
        g.recent.put(&words, t);
    }
    #[cfg(windows)]
    crate::pipeline::vk_warm::note_graphics(&g.shaders, state, colors, depth, samples, ia_rects);
    Ok(t)
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    use victory_shader::emit::{HostShader, UserData};
    use victory_shader::{HwStage, RootType};
    use victory_vk::shader::layout::RootViewKind;
    use victory_vk::shader::pipeline::{Pipeline, StagePush};

    use super::*;
    use crate::object::{S_OK, This, slot};
    use crate::pipeline::{
        Bytecode, ComputeHead, GraphicsHead, PIPELINE_IIDS, StreamDesc, create_compute,
        create_graphics, create_stream, prime_translation, vk_of,
    };

    // Stage 1 of the 12-11 cleanup: the translation cache keys made while dxil-spirv was a
    // route (`C:/victory-cache/vk-w21a-fctrl` and its kin) must still hit, so the revision
    // string is what the direct route built then, character for character.
    #[test]
    fn vk_cpu_the_cache_revision_is_the_one_the_warm_cache_was_made_with() {
        let options = victory_shader::emit_spirv::options::options_key();
        assert_eq!(
            revision(),
            format!(
                "dxil-spirv b540c8a2 api-2.79 victory-vk-options/1 extra=19,52,56 direct-spv-v12{options}"
            )
        );
    }

    // The rectangle stage's key hashes its two programs, each length-prefixed, and nothing
    // that a title program's key could equal.
    #[test]
    fn vk_cpu_a_rectangle_stage_key_program_follows_its_inputs() {
        let a = rect_key_program(b"vs", Some(b"ps"));
        assert_ne!(a, rect_key_program(b"vs", None));
        assert_ne!(a, rect_key_program(b"vsp", Some(b"s")));
        assert!(a.starts_with(b"rect-list-gs-spv/1"));
    }

    // --- fixtures ----------------------------------------------------------------------------

    // DXIL of three tiny shaders, compiled once with the Windows SDK's dxc 6.0 (`-T cs_6_0`,
    // `vs_6_0`, `ps_6_0`, entry `main`) from this source (ours, not a title's):
    //
    //   cs: cbuffer UserData : register(b0, space0) { uint4 ud; };
    //       RWByteAddressBuffer dst : register(u0, space1);
    //       [numthreads(64,1,1)] void main(uint3 t : SV_DispatchThreadID)
    //       { dst.Store(t.x * 4, t.x * ud.x + ud.y); }
    //   vs: cbuffer UserData : register(b0, space0) { uint4 ud; };
    //       float4 main(float2 pos : POSITION, uint tag : BLENDINDICES) : SV_Position
    //       { return float4(pos, asfloat(ud.x + tag), 1.0); }
    //   ps: cbuffer UserData : register(b0, space0) { uint4 ud; };
    //       float4 main(float4 p : SV_Position) : SV_Target0
    //       { return float4(asfloat(ud.x), 0.5, 0.0, 1.0); }
    //
    // The user data is the b0 of space 0 and the root UAV the u0 of space 1: the binding model
    // of `victory_vk::shader::layout`.
    /// 3056 bytes.
    const CS_DXIL: &str = "\
        445842434567a6a41924b315c8add7571c69b7dd01000000f00b0000070000003c0000004c0000005c0000006c000000\
        f4000000780600009406000053464930080000000000000000000000495347310800000000000000080000004f534731\
        0800000000000000080000005053563080000000340000000000000000000000000000000000000000000000ffffffff\
        050000000000000000000000400000000100000001000000010000000200000018000000020000000000000000000000\
        000000000d00000000000000070000000100000000000000000000000b0000000000000008000000006d61696e000000\
        00000000535441547c050000600005005f0100004458494c0001000010000000640500004243c0de210c000056010000\
        0b82200002000000130000000781239141c80449061032399201840c250508191e048b628014450242920b42a4103214\
        3808184b0a32528848901420434688a500193242e4480e909122c4504151818ce183e58a042946065118000008000000\
        1b8ce0ffffffff074002a80d86f0ffffffff032001d50662f8ffffffff019000491800000300000013826042204c0806\
        00000000892000002500000032224809206485049322a484049322e384a19014124c8a8c0b84a44c10602300250014e6\
        08c0a00c630c22470d973f610f21f9dc46152b31f9c86d23628c31e608103af70c973f610f21f921d00c0b8102540833\
        d22035471014238d3306a3561430d218638c71e80d049c264d11254cfe0a6fd84468c3101192b4514541442818248711\
        88e1105722a20e98001450aa7304a000131472c08774608736688779680372c0870daf500e6dd00e7a500e6d000f7a30\
        0772a0077320076d900e71a0077320076d900e78a0077320076d900e7160077a300772d006e9300772a0077320076d90\
        0e7640077a600774d006e6100776a0077320076d600e7320077a300772d006e6600774a0077640076de00e78a0077160\
        077a300772a007764007439e0008000000000000000000863c04100001000000000000000c7914200004000000000000\
        0018f2344000080000000000000030e47980001800000000000000200b0400000d000000321e981419114c908c092647\
        c604431a253002500c65512065500ea5501a8550800145406c04806e81509d01203b0340730600007918000061000000\
        1a034c90460213448f0c6feced4d0c24c625c745c60646c625e606044526864c06c7ec46e6266543104c108662823018\
        1b8481d820100485b1b909c2706c180e8498204c1507b239ba09c2804c109868c34228cb400c4cd334c086c099205814\
        91aab93239a230bab009c2906c400828228841023604d3060278286082504d14eac82608833241189609c2c04c108666\
        8230381b10e4c2884cdbb80d82d46d1808cb9b2008c00660c3408441186c08c460c33080c11890680b4b739b205cd204\
        6178360c67300c1b08c20c3834d85080411900551ab048739ba39b2391e6463737411820267465785f73746f72652cea\
        d2dce8e636206bc0b0411bb8c1f00643153636bb369734b23237ba294150850ccfc5ae4c6e2eedcd6d4a403421c373b1\
        0b63b32b939b121475c8f05ce6d0c2c8cae49adec8cad8a6044819323c17b9b2b9b73ab9b1b2b9290155890ccf852e0f\
        ae2cc8cded8d2e8c2eedcd6d6e8ae08d411d323c9732373ab93ca8b73437bab929411a7421c373197bab73a32b939b9b\
        12bc0100791800004c0000003308801cc4e11c6614013d88433884c38c4280077978077398710ce6000fed100ef4800e\
        330c421ec2c11dcea11c6630053d88433884831bcc033dc8433d8c033dcc788c7470077b08077948877070077a700376\
        788770208719cc110eec900ee1300f6e300fe3f00ef0500e3310c41dde211cd8211dc2611e6630893bbc833bd04339b4\
        033cbc833c84033bccf0147660077b680737688772680737808770908770600776280776f8057678877780875f088771\
        18877298877998812ceef00eeee00ef5c00eec300362c8a11ce4a11ccca11ce4a11cdc611cca211cc4811dca6106d690\
        4339c84339984339c84339b8c33894433888033b94c32fbc833cfc823bd4033bb0c30cc421077c70037a288776808719\
        d1430ef8e006e4200ee7e006f6100ef2c00ee1900fef500ff4000000712000001400000046500d97ef3c7e40150511b1\
        9313113e72db26b00d97ef3cbe1050454144a5030c25610002e623b76d03d270f9cee30b11014c440834c3425880345c\
        bef3f8d31111c0200e3e72db06403000d2000000000000004841534814000000000000004505b3f40d999ee5316c9c99\
        7d44b8444458494c5405000060000500550100004458494c00010000100000003c0500004243c0de210c00004c010000\
        0b82200002000000130000000781239141c80449061032399201840c250508191e048b628014450242920b42a4103214\
        3808184b0a32528848901420434688a500193242e4480e909122c4504151818ce183e58a042946065118000008000000\
        1b8ce0ffffffff074002a80d86f0ffffffff032001d50662f8ffffffff019000491800000300000013826042204c0806\
        00000000892000002500000032224809206485049322a484049322e384a19014124c8a8c0b84a44c10602300250014e6\
        08c0a00c630c22470d973f610f21f9dc46152b31f9c86d23628c31e608103af70c973f610f21f921d00c0b8102540833\
        d22035471014238d3306a3561430d218638c71e80d049c264d11254cfe0a6fd84468c3101192b4514541442818248711\
        88e1105722a20e98001450aa7304a000131472c08774608736688779680372c0870daf500e6dd00e7a500e6d000f7a30\
        0772a0077320076d900e71a0077320076d900e78a0077320076d900e7160077a300772d006e9300772a0077320076d90\
        0e7640077a600774d006e6100776a0077320076d600e7320077a300772d006e6600774a0077640076de00e78a0077160\
        077a300772a007764007439e0000000000000000000000863c04100001000000000000000c7914200004000000000000\
        0018f2344000080000000000000030e47980001800000000000000200b0400000b000000321e981419114c908c092647\
        c604431a2530025012c550160552080518406c04806e81909d01a03903000000791800003c0000001a034c9046021344\
        8f0c6feced4d0c24c625c745c60646c625e606044526864c06c7ec46e6266543104c1086628230181b848198200cc706\
        6130288ccd4d100664c38024c4046182084c10866482c0341b1662610662681cc7013604cf04c17a260883b201212286\
        200609d8104c1b0800a28009820090680b4b739b205cce046158260803b361d08661034160d9b6a1b02ea0e2aab0b1d9\
        b5b9a49195b9d14d09822a64782e76657273696f6e5302a209199e8b5d189b5d99dc94c0a84386e7328716465626d7f4\
        4656c6362548ca90e1b9c895cdbdd5c98d95cd4d09a83a64782e656e747279506f696e747353020e791800004c000000\
        3308801cc4e11c6614013d88433884c38c4280077978077398710ce6000fed100ef4800e330c421ec2c11dcea11c6630\
        053d88433884831bcc033dc8433d8c033dcc788c7470077b08077948877070077a700376788770208719cc110eec900e\
        e1300f6e300fe3f00ef0500e3310c41dde211cd8211dc2611e6630893bbc833bd04339b4033cbc833c84033bccf01476\
        60077b680737688772680737808770908770600776280776f8057678877780875f08877118877298877998812ceef00e\
        eee00ef5c00eec300362c8a11ce4a11ccca11ce4a11cdc611cca211cc4811dca6106d6904339c84339984339c84339b8\
        c33894433888033b94c32fbc833cfc823bd4033bb0c30cc421077c70037a288776808719d1430ef8e006e4200ee7e006\
        f6100ef2c00ee1900fef500ff4000000712000001400000046500d97ef3c7e40150511b19313113e72db26b00d97ef3c\
        be1050454144a5030c25610002e623b76d03d270f9cee30b11014c440834c3425880345cbef3f8d31111c0200e3e72db\
        06403000d2000000612000001b0000001304412c10000000050000003466004aae7403caae084a31804e091401000000\
        230609008260d05887304dcc884102802018341722505433626000200806848654230607008260a06888608d26044005\
        838c260c41090194c1dc8841038020183c1e9304911045d18200000000000000\
    ";

    /// 3576 bytes.
    const VS_DXIL: &str = "\
        44584243f6ca392a7ca1ef34fde9e6a88aa2f43801000000f80d0000070000003c0000004c000000b4000000f0000000\
        cc010000cc070000e8070000534649300800000000000000000000004953473160000000020000000800000000000000\
        480000000000000000000000030000000000000003030000000000000000000051000000000000000000000001000000\
        010000000101000000000000504f534954494f4e00424c454e44494e44494345530000004f5347313400000001000000\
        080000000000000028000000000000000100000003000000000000000f0000000000000053565f506f736974696f6e00\
        50535630d4000000340000000100000000000000000000000000000000000000ffffffff010000000201000201000000\
        000000000000000000000000170000000100000018000000020000000000000000000000000000000d00000000000000\
        1c00000000504f534954494f4e00424c454e44494e4449434553006d61696e0001000000000000001000000001000000\
        0000000001004200030000000a0000000000000001014100010000000000000000000000010044030304000001000000\
        0200000000000000000000000400000000000000000000000000000053544154f8050000600001007e0100004458494c\
        0001000010000000e00500004243c0de210c0000750100000b82200002000000130000000781239141c8044906103239\
        9201840c250508191e048b628014450242920b42a41032143808184b0a32528848901420434688a500193242e4480e90\
        9122c4504151818ce183e58a0429460651180000080000001b8ce0ffffffff074002a80d84f0ffffffff03206d3086ff\
        ffffff1f0009a800491800000300000013826042204c080600000000892000002100000032224809206485049322a484\
        049322e384a19014124c8a8c0b84a44c106423002500146600e608c0608e0029c620841442a61884105208a162004248\
        19a48e1a2e7fc21e42f2b98d2a5662f291db4604218450b967b8fc097b08c90f8166580814b44230e208bd3982a0188e\
        144222c9818061048238c49588a803260005956c1e100000131472c08774608736688779680372c0870daf500e6dd00e\
        7a500e6d000f7a300772a0077320076d900e71a0077320076d900e78a0077320076d900e7160077a300772d006e93007\
        72a0077320076d900e7640077a600774d006e6100776a0077320076d600e7320077a300772d006e6600774a007764007\
        6de00e78a0077160077a300772a007764007439e0008000000000000000000863c06100001000000000000000c791020\
        00020000000000000018f2284000080000000000000030e4798000180000000000000060c82301013000000000000000\
        401608000f000000321e981419114c908c092647c6044322253002500c055206e5500aa55108e541a52446008aa0144a\
        a00c0a81ec0c00dd1900c2631d05110800400000791800007b0000001a034c90460213448f0c6feced4d0c24c625c745\
        c60646c625e606044526864c06c7ec46e6266543104c10086382401c1b8481d820100405bbb90902816c180e8498205c\
        1891aab93239a230bab00902916c400865218881013604cd0602001c6082605d14eac8260884324120960902c14c1088\
        668240381b1024928889aaac0d02736d1808089b2008c00660c3406cdb8680db300c5a3741c0b20dc147a22d2ccd8d08\
        d4d3541255d293d304a180260845b42120260885b44190a40d0b21066340066540068319106470066484988a9c88929c\
        8892868aa62608c5344128a80d82346c58863450033228033218d660200336d820a0411b7099b2fa827a9b4ba34b7b73\
        9b2014d504a1b02608c4b34190e460c342bcc118c04119c4c110070419ccc186800e360c6e5007c086420b033b780016\
        696e73747324d2dce8e668cca59d7db191d1984b3bfb9aa3db80e0419507831e487b60556163b36b7349232b73a39b12\
        0455c8f05ceccae4e6d2dedca6044413323c17bb3036bb32b9294151870ccf650e2d8cac4caee98dac8c6d4a809421c3\
        73912b9b7bab931b2b9b9b123895c8f05ce8f2e0ca82dcdcdee8c2e8d2dedce6a6085857870ccfc52eadec2e896c8a2e\
        8cae6c4af0d521c3732973a393cb837a4b73a39b9b12d84117323c97b1b73a37ba32b9b929c11e00791800004c000000\
        3308801cc4e11c6614013d88433884c38c4280077978077398710ce6000fed100ef4800e330c421ec2c11dcea11c6630\
        053d88433884831bcc033dc8433d8c033dcc788c7470077b08077948877070077a700376788770208719cc110eec900e\
        e1300f6e300fe3f00ef0500e3310c41dde211cd8211dc2611e6630893bbc833bd04339b4033cbc833c84033bccf01476\
        60077b680737688772680737808770908770600776280776f8057678877780875f08877118877298877998812ceef00e\
        eee00ef5c00eec300362c8a11ce4a11ccca11ce4a11cdc611cca211cc4811dca6106d6904339c84339984339c84339b8\
        c33894433888033b94c32fbc833cfc823bd4033bb0c30cc421077c70037a288776808719d1430ef8e006e4200ee7e006\
        f6100ef2c00ee1900fef500ff4000000712000001800000046b00d97ef3cbe1050454144a5030c25610002e623b76d05\
        d270f9cee30b11014c440834c34258c0345cbef3f88b030c62f350935fdcb6094cc3e53b8fbf38c020360f35f9c86ddb\
        40355cbef3f8d2e444044a4d0f35f9c56d1b00c10048030000000000484153481400000000000000ed7b19e4a59fb086\
        05c52b21d9ecb00b4458494c0806000060000100820100004458494c0001000010000000f00500004243c0de210c0000\
        790100000b82200002000000130000000781239141c80449061032399201840c250508191e048b628014450242920b42\
        a41032143808184b0a32528848901420434688a500193242e4480e909122c4504151818ce183e58a0429460651180000\
        080000001b8ce0ffffffff074002a80d84f0ffffffff03206d3086ffffffff1f0009a800491800000300000013826042\
        204c080600000000892000002100000032224809206485049322a484049322e384a19014124c8a8c0b84a44c10642300\
        2500146600e608c0608e0029c620841442a61884105208a16200424819a48e1a2e7fc21e42f2b98d2a5662f291db4604\
        218450b967b8fc097b08c90f8166580814b44230e208bd3982a0188e144222c9818061048238c49588a803260005956c\
        1e100000131472c08774608736688779680372c0870daf500e6dd00e7a500e6d000f7a300772a0077320076d900e71a0\
        077320076d900e78a0077320076d900e7160077a300772d006e9300772a0077320076d900e7640077a600774d006e610\
        0776a0077320076d600e7320077a300772d006e6600774a0077640076de00e78a0077160077a300772a007764007439e\
        0000000000000000000000863c06100001000000000000000c79102000020000000000000018f2284000080000000000\
        000030e4798000180000000000000060c82301013000000000000000401608000d000000321e981419114c908c092647\
        c60443222530025012c5502065501e544a6204a0084aa104caa010e8ce00101eeb288840000002007918000058000000\
        1a034c90460213448f0c6feced4d0c24c625c745c60646c625e606044526864c06c7ec46e6266543104c10086382401c\
        1b8481982010c806613028d8cd4d108864c38024c404e1a2084c10086503422c0c410c0db02170361000f0001304acda\
        104413040120d11696e64604ea692a892ae9c9698250341384c2d910101384e2992010cb0641d3362c44655dd83564c4\
        b59111622a72224a72224a1a2a9a9a2014d004a1883608dab061193aefc2aee11b2e30d8207061c065caea0bea6d2e8d\
        2eedcd6d8250481384629a2010cc064133830d0b310616196065309401719dc186000d360c629006c08662a2d40002aa\
        b0b1d9b5b9a49195b9d14d09822a64782e76657273696f6e5302a209199e8b5d189b5d99dc94c0a84386e73287164656\
        26d7f44656c6362548ca90e1b9c895cdbdd5c98d95cd4d099e3a64782e76696577496453746174655382a80e199e4b99\
        1b9d5c1ed45b9a1bdddc94400d000000791800004c0000003308801cc4e11c6614013d88433884c38c42800779780773\
        98710ce6000fed100ef4800e330c421ec2c11dcea11c6630053d88433884831bcc033dc8433d8c033dcc788c7470077b\
        08077948877070077a700376788770208719cc110eec900ee1300f6e300fe3f00ef0500e3310c41dde211cd8211dc261\
        1e6630893bbc833bd04339b4033cbc833c84033bccf0147660077b680737688772680737808770908770600776280776\
        f8057678877780875f08877118877298877998812ceef00eeee00ef5c00eec300362c8a11ce4a11ccca11ce4a11cdc61\
        1cca211cc4811dca6106d6904339c84339984339c84339b8c33894433888033b94c32fbc833cfc823bd4033bb0c30cc4\
        21077c70037a288776808719d1430ef8e006e4200ee7e006f6100ef2c00ee1900fef500ff40000007120000018000000\
        46b00d97ef3cbe1050454144a5030c25610002e623b76d05d270f9cee30b11014c440834c34258c0345cbef3f88b030c\
        62f350935fdcb6094cc3e53b8fbf38c020360f35f9c86ddb40355cbef3f8d2e444044a4d0f35f9c56d1b00c100480300\
        61200000270000001304412c100000000600000014470088944221cc00945cd9d11823004110c43f0000000023060900\
        82602061836359c7884102802018209c815d503162900020080686776058648c182400088281f12159f61c2306070082\
        60f07406a18d26044005055c3076c4200140100c1431703cef32460c120004c1401103c7f3a862c4200140100c143170\
        3ccf0a460c120004c1401103c7f3a6040100000000000000\
    ";

    /// 3180 bytes.
    const PS_DXIL: &str = "\
        44584243c43512ec91f98113fa6ccf78fd2836ab010000006c0c0000070000003c0000004c00000088000000c4000000\
        6c010000e406000000070000534649300800000000000000000000004953473134000000010000000800000000000000\
        28000000000000000100000003000000000000000f0000000000000053565f506f736974696f6e004f53473134000000\
        01000000080000000000000028000000000000004000000003000000000000000f0000000000000053565f5461726765\
        7400000050535630a0000000340000000000000000000000000000000000000000000000ffffffff0000000001010001\
        01000000000000000000000000000000010000000100000018000000020000000000000000000000000000000d000000\
        0000000008000000006d61696e0000000100000000000000100000000000000000000000010044030304000000000000\
        000000000100441003000000000000000000000000000000000000005354415470050000600000005c0100004458494c\
        0001000010000000580500004243c0de210c0000530100000b82200002000000130000000781239141c8044906103239\
        9201840c250508191e048b628014450242920b42a41032143808184b0a32528848901420434688a500193242e4480e90\
        9122c4504151818ce183e58a0429460651180000060000001b88e0ffffffff0740da6008ffffffff3f00125001000000\
        49180000020000001382604220000000892000001e00000032224809206485049322a484049322e384a19014124c8a8c\
        0b84a44c10542300250014e608c0608e009901280618639042e6a8e1f227ec21249fdba86225261fb96d448c3106917b\
        86cb9fb08790fc1068868540412a041a6ad09a23088aa10619a3911b0818462086435c89883a6002501049a6c1000000\
        131472c08774608736688779680372c0870daf500e6dd00e7a500e6d000f7a300772a0077320076d900e71a007732007\
        6d900e78a0077320076d900e7160077a300772d006e9300772a0077320076d900e7640077a600774d006e6100776a007\
        7320076d600e7320077a300772d006e6600774a0077640076de00e78a0077160077a300772a007764007439e00080000\
        00000000000000863c06100001000000000000000c79162000040000000000000018f238400008000000000000009005\
        020000000f000000321e981419114c908c092647c604431a253002500c055206e5500aa55108e55112444aa20c0a6104\
        a04048ce00d09c01203a96411000000000000000791800006d0000001a034c90460213448f0c6feced4d0c24c625c745\
        c60646c625e606044526864c06c7ec46e6266543104c1006628230141b8481d820100405b8b909c2606c180e8498204c\
        1591aab93239a230bab009c2706c400865218881013604cd0602001c6082205114eac82608033241189209c2a04c1086\
        658230301b1024928889aaac0d02736d1808089b2008c00660c3406cdb8680db300c5a3741a0ac0dc147a22d2ccd8dcb\
        94d517d4db5c1a5dda9bdb048178260804b42120260844344120a40d0b210663400665600683191067006c08d080c994\
        d5175598dc5919dd048198260843b34190d860c342a8c118ac41199cc16006c419b4c186c00d360c69f006c086420b03\
        38780016696e7374731384c1a1319776f63547b781908339a003ab0a1b9b5d9b4b1a59991bdd9420a84286e762572637\
        97f6e63625209a90e1b9d885b1d995c94d098a3a64782e7368616465724d6f64656c5302a40c199e8b5cd9dc5b9ddc58\
        d9dc94c0a94486e74297075716e4e6f646174697f6e6363745c0ba3a64782e76696577496453746174655382af0e199e\
        4b991b9d5c1ed45b9a1bdddc94000eba90e1b98cbdd5b9d195c9cd4d09e80000791800004c0000003308801cc4e11c66\
        14013d88433884c38c4280077978077398710ce6000fed100ef4800e330c421ec2c11dcea11c6630053d88433884831b\
        cc033dc8433d8c033dcc788c7470077b08077948877070077a700376788770208719cc110eec900ee1300f6e300fe3f0\
        0ef0500e3310c41dde211cd8211dc2611e6630893bbc833bd04339b4033cbc833c84033bccf0147660077b6807376887\
        72680737808770908770600776280776f8057678877780875f08877118877298877998812ceef00eeee00ef5c00eec30\
        0362c8a11ce4a11ccca11ce4a11cdc611cca211cc4811dca6106d6904339c84339984339c84339b8c33894433888033b\
        94c32fbc833cfc823bd4033bb0c30cc421077c70037a288776808719d1430ef8e006e4200ee7e006f6100ef2c00ee190\
        0fef500ff4000000712000001000000026b00d97ef3cbe1050454144a5030c25610002e623b76d03d270f9cee30b1101\
        4c440834c3425840355cbef3f8d2e444044a4d0f35f9c56d1b00c1004803000000000000484153481400000000000000\
        ee0f8cb1368cfde6d3e29f41fb6d231b4458494c6405000060000000590100004458494c00010000100000004c050000\
        4243c0de210c0000500100000b82200002000000130000000781239141c80449061032399201840c250508191e048b62\
        8014450242920b42a41032143808184b0a32528848901420434688a500193242e4480e909122c4504151818ce183e58a\
        0429460651180000060000001b88e0ffffffff0740da6008ffffffff3f00125001000000491800000200000013826042\
        20000000892000001e00000032224809206485049322a484049322e384a19014124c8a8c0b84a44c10542300250014e6\
        08c0608e009901280618639042e6a8e1f227ec21249fdba86225261fb96d448c3106917b86cb9fb08790fc1068868540\
        412a041a6ad09a23088aa10619a3911b0818462086435c89883a6002501049a6c1000000131472c08774608736688779\
        680372c0870daf500e6dd00e7a500e6d000f7a300772a0077320076d900e71a0077320076d900e78a0077320076d900e\
        7160077a300772d006e9300772a0077320076d900e7640077a600774d006e6100776a0077320076d600e7320077a3007\
        72d006e6600774a0077640076de00e78a0077160077a300772a007764007439e0000000000000000000000863c061000\
        01000000000000000c79162000040000000000000018f238400008000000000000009005020000000c000000321e9814\
        19114c908c092647c604431a2530025012c5502065501e444aa20c0a6104a04068ce00101dcb20080000000079180000\
        4d0000001a034c90460213448f0c6feced4d0c24c625c745c60646c625e606044526864c06c7ec46e6266543104c1006\
        628230141b848198200cc606613028c0cd4d108663c38024c4046182084c10066403422c0c410c0db02170361000f000\
        13042ada104413040120d11696e6c665caea0bea6d2e8d2eedcd6d82402c130482d910101304a2992010ce8685a8ac0b\
        cb868cd0800dc1c664caea8b2a4ceeac8c6e82403c13842199200cca06e103830d0bd1591ea60d19a185c186400c360c\
        dc18001b8a89220308a8c2c666d7e6924656e646372508aa90e1b9d895c9cda5bdb94d09882664782e76616c76657253\
        02a30e199ecb1c5a1859995cd31b5919db9420294386e7225736f75627375636372578ea90e1b9d8a595dd25914dd185\
        d1954d09a23a64782e656e747279506f696e747353023200791800004c0000003308801cc4e11c6614013d88433884c3\
        8c4280077978077398710ce6000fed100ef4800e330c421ec2c11dcea11c6630053d88433884831bcc033dc8433d8c03\
        3dcc788c7470077b08077948877070077a700376788770208719cc110eec900ee1300f6e300fe3f00ef0500e3310c41d\
        de211cd8211dc2611e6630893bbc833bd04339b4033cbc833c84033bccf0147660077b68073768877268073780877090\
        8770600776280776f8057678877780875f08877118877298877998812ceef00eeee00ef5c00eec300362c8a11ce4a11c\
        cca11ce4a11cdc611cca211cc4811dca6106d6904339c84339984339c84339b8c33894433888033b94c32fbc833cfc82\
        3bd4033bb0c30cc421077c70037a288776808719d1430ef8e006e4200ee7e006f6100ef2c00ee1900fef500ff4000000\
        712000001000000026b00d97ef3cbe1050454144a5030c25610002e623b76d03d270f9cee30b11014c440834c3425840\
        355cbef3f8d2e444044a4d0f35f9c56d1b00c10048030000612000001e0000001304412c1000000008000000344aa1e4\
        ca8e48119400b511002a23006304200882f83746008220087f000000230609008260e060886159c488c1018020182c1a\
        125ca309017041d911830400413030bc46d3a260c4200140100c0cafd1b4a418314800100403c36b344d39460c120004\
        c1c0f01a4d9b0c0400000000\
    ";

    fn hex(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("hex"))
            .collect()
    }

    fn put(buf: &mut [u8], at: usize, v: u32) {
        buf[at..at + 4].copy_from_slice(&v.to_le_bytes());
    }

    /// A stream of subobjects, each `(type, offset of its data, data)` in a
    /// slot of the size the title's streams give it.
    fn stream_of(subs: &[(u32, usize, Vec<u8>)]) -> Vec<u8> {
        let mut out = Vec::new();
        for (kind, at, data) in subs {
            let (len, _) = crate::pipeline::subobject(*kind).expect("a sized subobject");
            let mut s = vec![0u8; len];
            s[..4].copy_from_slice(&kind.to_le_bytes());
            s[*at..*at + data.len()].copy_from_slice(data);
            out.extend(s);
        }
        out
    }

    /// A shader subobject's data: the bytecode's pointer and size.
    fn bytecode(code: &[u8]) -> Vec<u8> {
        let mut d = (code.as_ptr() as u64).to_le_bytes().to_vec();
        d.extend((code.len() as u64).to_le_bytes());
        d
    }

    /// D3D12_BLEND_DESC with the defaults in all eight targets.
    fn blend_default() -> Vec<u8> {
        let mut b = vec![0u8; 328];
        for i in 0..8 {
            let at = 8 + i * 40;
            for (field, v) in [(8, 2), (12, 1), (16, 1), (20, 2), (24, 1), (28, 1), (32, 4)] {
                put(&mut b, at + field, v);
            }
            b[at + 36] = 0xf;
        }
        b
    }

    /// The offset of `field` of render target `i` in D3D12_BLEND_DESC.
    fn target(i: usize, field: usize) -> usize {
        8 + i * 40 + field
    }

    fn words(w: &[u32]) -> Vec<u8> {
        w.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// D3D12_DEPTH_STENCIL_DESC1.
    fn depth1(w: [u32; 4], masks: [u8; 2], faces: [[u32; 4]; 2], bounds: u32) -> Vec<u8> {
        let mut b = vec![0u8; 56];
        for (i, v) in w.into_iter().enumerate() {
            put(&mut b, i * 4, v);
        }
        b[16] = masks[0];
        b[17] = masks[1];
        for (i, f) in faces.into_iter().enumerate() {
            for (k, v) in f.into_iter().enumerate() {
                put(&mut b, 20 + i * 16 + k * 4, v);
            }
        }
        put(&mut b, 52, bounds);
        b
    }

    /// D3D12_INPUT_ELEMENT_DESC.
    #[repr(C)]
    struct Element {
        name: *const u8,
        index: u32,
        format: u32,
        slot: u32,
        offset: u32,
        class: u32,
        rate: u32,
    }
    const _: () = assert!(std::mem::size_of::<Element>() == 32);

    fn element(name: &'static [u8], index: u32, format: u32, slot: u32, offset: u32) -> Element {
        Element {
            name: name.as_ptr(),
            index,
            format,
            slot,
            offset,
            class: 0,
            rate: 0,
        }
    }

    /// The input layout subobject's data: the elements' pointer and count.
    fn layout(elements: &[Element]) -> Vec<u8> {
        let mut d = (elements.as_ptr() as u64).to_le_bytes().to_vec();
        d.extend((elements.len() as u32).to_le_bytes());
        d
    }

    // --- PsoState to GraphicsKey, CPU ---------------------------------------------------------

    fn no_stages() -> Vec<(Stage, [u8; 32])> {
        vec![(Stage::Vertex, [1; 32]), (Stage::Pixel, [2; 32])]
    }

    /// The key of `state` drawn into `colors`, the state declaring as many
    /// render targets as there are slots (see `vk_cpu_undeclared_slots_are_not_written`).
    fn key(state: &PsoState, colors: &[u32], depth: u32) -> Result<GraphicsKey, Why> {
        let mut state = state.clone();
        state.target_count = colors.len() as u32;
        key_of(&state, &Bound::new(colors, depth, 1), no_stages(), &[])
    }

    // P4, vk-lead 12-02: the default state (what a stream without subobjects
    // leaves) is D3D12's: solid, back faces culled, depth clip, blending off,
    // depth test less with writes; the key takes its formats from what is bound.
    #[test]
    fn vk_cpu_default_state_keys_as_the_d3d12_defaults() {
        let state = PsoState::default();
        let k = key(&state, &[28], 0).unwrap();
        assert_eq!(k.stages, no_stages());
        assert_eq!(k.color_formats, [vk::Format::R8G8B8A8_UNORM]);
        assert_eq!(k.depth_format, vk::Format::UNDEFINED);
        assert_eq!(k.stencil_format, vk::Format::UNDEFINED);
        assert_eq!(k.samples, vk::SampleCountFlags::TYPE_1);
        assert_eq!(k.sample_mask, u32::MAX);
        assert_eq!(k.blend, [blend_off()]);
        assert!(!k.alpha_to_coverage);
        assert_eq!(
            k.raster,
            Raster {
                cull: vk::CullModeFlags::BACK,
                front_ccw: false,
                fill_wireframe: false,
                depth_bias: None,
                depth_bias_d24: false,
                depth_clip: true,
                conservative: false,
            }
        );
        // No depth attachment: the depth test is off in the key.
        assert!(!k.depth_stencil.depth_test && !k.depth_stencil.depth_write);
        assert!(k.depth_stencil.stencil.is_none());
        assert!(k.vertex_input.is_empty());
        assert_eq!(k.topology_class, vk::PrimitiveTopology::TRIANGLE_LIST);
        assert!(!k.strip_cut && !k.rect_list);

        // With one, D3D12's default test and writes are on.
        let k = key(&state, &[28], 40).unwrap();
        assert_eq!(k.depth_format, vk::Format::D32_SFLOAT);
        assert_eq!(k.stencil_format, vk::Format::UNDEFINED);
        assert!(k.depth_stencil.depth_test && k.depth_stencil.depth_write);
        assert_eq!(k.depth_stencil.depth_compare, vk::CompareOp::LESS);
        // The same key twice is the same key (the pool's "one pipeline per key").
        assert_eq!(k, key(&state, &[28], 40).unwrap());
        // Another bound format is another key; the PSO's own are not read.
        assert_ne!(k, key(&state, &[10], 40).unwrap());
        let mut declared = state.clone();
        declared.target_formats[0] = 10;
        declared.target_count = 1;
        declared.depth_format = 45;
        assert_eq!(key(&declared, &[28], 40).unwrap(), k);
        // Trailing empty slots are not targets; an empty slot between is undefined.
        assert_eq!(
            key(&state, &[28, 0, 0], 0).unwrap(),
            key(&state, &[28], 0).unwrap()
        );
        let k = key(&state, &[0, 28], 0).unwrap();
        assert_eq!(
            k.color_formats,
            [vk::Format::UNDEFINED, vk::Format::R8G8B8A8_UNORM]
        );
        assert_eq!(k.blend[0], blend_off());
        assert!(
            key(&state, &[0xfff], 0).is_err(),
            "a format with no mapping"
        );
        // Samples come from the bound count (at least one).
        let k = key_of(&state, &Bound::new(&[28], 0, 4), no_stages(), &[]).unwrap();
        assert_eq!(k.samples, vk::SampleCountFlags::TYPE_4);
        assert_eq!(Bound::new(&[28], 0, 0).samples, 1);
    }

    /// The stream the title builds for [`vk_cpu_stream_state_matches_the_d3d12_description`]
    /// (and the card tests' graphics PSO): every state subobject with values of its own.
    /// `exotic`: conservative rasterization and a strip cut, which the device does not take
    /// (VK_EXT_conservative_rasterization, primitiveTopologyListRestart: the card test leaves them off).
    fn rich_stream(elements: &[Element], stages: &[(u32, Vec<u8>)], exotic: bool) -> Vec<u8> {
        let mut blend = blend_default();
        put(&mut blend, 0, 1); // alpha to coverage
        put(&mut blend, 4, 1); // independent
        put(&mut blend, target(0, 0), 1); // target 0 blends
        put(&mut blend, target(0, 8), 5); // SRC_ALPHA
        put(&mut blend, target(0, 12), 6); // INV_SRC_ALPHA
        put(&mut blend, target(0, 28), 5); // alpha operation MAX
        blend[target(0, 36)] = 0x7;
        put(&mut blend, target(1, 4), 1); // target 1: a logic operation
        put(&mut blend, target(1, 32), 10); // XOR
        let raster = words(&[
            2,
            2,
            1,
            (-7i32) as u32,
            0.5f32.to_bits(),
            2.0f32.to_bits(),
            0,
            1,
            0,
            0,
            u32::from(exotic),
        ]);
        let depth = depth1([1, 0, 4, 1], [0x3c, 0xf0], [[2, 3, 4, 5], [6, 7, 8, 2]], 1);
        let mut targets = words(&[28, 10, 0, 0, 0, 0, 0, 0]);
        targets.extend(2u32.to_le_bytes());
        let mut subs: Vec<(u32, usize, Vec<u8>)> = stages
            .iter()
            .map(|(kind, code)| (*kind, 8, code.clone()))
            .collect();
        subs.extend([
            (8, 4, blend),
            (9, 4, 0x55u32.to_le_bytes().to_vec()),
            (10, 4, raster),
            (21, 4, depth),
            (12, 8, layout(elements)),
            (13, 4, u32::from(exotic).to_le_bytes().to_vec()),
            (14, 4, 3u32.to_le_bytes().to_vec()),
            (15, 4, targets),
            (16, 4, 45u32.to_le_bytes().to_vec()),
            (17, 4, words(&[1, 0])),
        ]);
        stream_of(&subs)
    }

    // Main 12-13: a slot at or past the declared target count is keyed with
    // no write mask (the bound RTV of a 0-RT or 1-RT pipeline must stay
    // untouched), whatever blend state the stream carries.
    #[test]
    fn vk_cpu_undeclared_slots_are_not_written() {
        let mut s = PsoState::default();
        s.blend.targets[0].write_mask = 0xf;
        let bound = Bound::new(&[28, 28, 28], 0, 1);
        let keyed = |count: u32| {
            let mut s = s.clone();
            s.target_count = count;
            key_of(&s, &bound, no_stages(), &[]).unwrap().blend
        };
        let none = blend_unwritten();
        assert_eq!(none.write_mask, vk::ColorComponentFlags::empty());
        assert!(!none.enable);
        // 0 targets: nothing is written; 1: slot 0 only; 3: all.
        assert_eq!(keyed(0), [none, none, none]);
        assert_eq!(keyed(1), [blend_off(), none, none]);
        assert_eq!(keyed(3), [blend_off(), blend_off(), blend_off()]);
        // An empty bound slot stays an empty slot.
        let mut s0 = s.clone();
        s0.target_count = 0;
        let k = key_of(&s0, &Bound::new(&[0, 28], 0, 1), no_stages(), &[]).unwrap();
        assert_eq!(k.blend, [blend_off(), none]);
        // The key differs from the declared one only in those slots.
        assert_ne!(keyed(1), keyed(3));
    }

    // P4, vk-lead 12-02: blending is per target when independent, else
    // target 0's; a logic operation replaces blending; every D3D12 factor and
    // operation has its Vulkan one, and no other value passes.
    #[test]
    fn vk_cpu_blend_follows_independence_and_maps_every_enumerator() {
        let mut s = PsoState::default();
        s.blend.targets[0].enable = 1;
        s.blend.targets[0].src = 16;
        s.blend.targets[0].dest = 21;
        s.blend.targets[0].write_mask = 0x9;
        s.blend.targets[2].enable = 1;
        // Not independent: target 0's state is every target's.
        let k = key(&s, &[28, 28, 28], 0).unwrap();
        assert_eq!(k.blend[0], k.blend[1]);
        assert_eq!(k.blend[0], k.blend[2]);
        assert!(k.blend[0].enable);
        assert_eq!(k.blend[0].color.0, vk::BlendFactor::SRC1_COLOR);
        assert_eq!(
            k.blend[0].color.1,
            vk::BlendFactor::ONE_MINUS_CONSTANT_ALPHA
        );
        assert_eq!(
            k.blend[0].write_mask,
            vk::ColorComponentFlags::R | vk::ColorComponentFlags::A
        );
        // Independent: each its own.
        s.blend.independent = 1;
        let k = key(&s, &[28, 28, 28], 0).unwrap();
        assert!(k.blend[0].enable && !k.blend[1].enable && k.blend[2].enable);
        assert_eq!(k.blend[1], blend_off());
        // The factors, in D3D12's numbering (12 and 13 are not factors).
        let factors = [
            (1, vk::BlendFactor::ZERO),
            (2, vk::BlendFactor::ONE),
            (3, vk::BlendFactor::SRC_COLOR),
            (4, vk::BlendFactor::ONE_MINUS_SRC_COLOR),
            (5, vk::BlendFactor::SRC_ALPHA),
            (6, vk::BlendFactor::ONE_MINUS_SRC_ALPHA),
            (7, vk::BlendFactor::DST_ALPHA),
            (8, vk::BlendFactor::ONE_MINUS_DST_ALPHA),
            (9, vk::BlendFactor::DST_COLOR),
            (10, vk::BlendFactor::ONE_MINUS_DST_COLOR),
            (11, vk::BlendFactor::SRC_ALPHA_SATURATE),
            (14, vk::BlendFactor::CONSTANT_COLOR),
            (15, vk::BlendFactor::ONE_MINUS_CONSTANT_COLOR),
            (16, vk::BlendFactor::SRC1_COLOR),
            (17, vk::BlendFactor::ONE_MINUS_SRC1_COLOR),
            (18, vk::BlendFactor::SRC1_ALPHA),
            (19, vk::BlendFactor::ONE_MINUS_SRC1_ALPHA),
            (20, vk::BlendFactor::CONSTANT_ALPHA),
            (21, vk::BlendFactor::ONE_MINUS_CONSTANT_ALPHA),
        ];
        for (d3d, want) in factors {
            assert_eq!(blend_factor(d3d), Ok(want), "factor {d3d}");
        }
        for bad in [0, 12, 13, 22] {
            assert!(blend_factor(bad).is_err(), "factor {bad}");
        }
        let ops = [
            vk::BlendOp::ADD,
            vk::BlendOp::SUBTRACT,
            vk::BlendOp::REVERSE_SUBTRACT,
            vk::BlendOp::MIN,
            vk::BlendOp::MAX,
        ];
        for (i, want) in ops.into_iter().enumerate() {
            assert_eq!(blend_op(i as u32 + 1), Ok(want));
        }
        assert!(blend_op(0).is_err() && blend_op(6).is_err());
        // Logic operations: D3D12 numbers them 0..15 in its own order.
        let logic = [
            vk::LogicOp::CLEAR,
            vk::LogicOp::SET,
            vk::LogicOp::COPY,
            vk::LogicOp::COPY_INVERTED,
            vk::LogicOp::NO_OP,
            vk::LogicOp::INVERT,
            vk::LogicOp::AND,
            vk::LogicOp::NAND,
            vk::LogicOp::OR,
            vk::LogicOp::NOR,
            vk::LogicOp::XOR,
            vk::LogicOp::EQUIVALENT,
            vk::LogicOp::AND_REVERSE,
            vk::LogicOp::AND_INVERTED,
            vk::LogicOp::OR_REVERSE,
            vk::LogicOp::OR_INVERTED,
        ];
        for (i, want) in logic.into_iter().enumerate() {
            assert_eq!(logic_op(i as u32), Ok(want));
        }
        assert!(logic_op(16).is_err());
        // A logic operation replaces blending, whatever the title also set.
        let mut s = PsoState::default();
        s.blend.targets[0].enable = 1;
        s.blend.targets[0].logic_op_enable = 1;
        s.blend.targets[0].logic_op = 6;
        let b = key(&s, &[28], 0).unwrap().blend[0];
        assert!(!b.enable);
        assert_eq!(b.logic_op, Some(vk::LogicOp::AND));
        // A state with a value no D3D12 enumerates is refused, not guessed.
        s.blend.targets[0].src = 99;
        assert!(key(&s, &[28], 0).is_err());
    }

    // P4, vk-lead 12-02: the depth and stencil test follow the bound depth
    // format: off without one, stencil off without a stencil aspect; the
    // comparison functions and stencil operations map by their D3D12 numbers.
    #[test]
    fn vk_cpu_depth_stencil_follows_the_bound_depth_format() {
        let mut s = PsoState::default();
        s.depth.stencil_enable = 1;
        s.depth.depth_func = 7;
        s.depth_bounds = true;
        let none = key(&s, &[28], 0).unwrap();
        assert!(!none.depth_stencil.depth_test && none.depth_stencil.stencil.is_none());
        assert!(!none.depth_stencil.depth_bounds_test);
        assert_eq!(
            (
                none.depth_stencil.stencil_read_mask,
                none.depth_stencil.stencil_write_mask
            ),
            (0xff, 0xff)
        );
        // D32_FLOAT: a depth test, no stencil aspect.
        let d32 = key(&s, &[28], 40).unwrap();
        assert!(d32.depth_stencil.depth_test && d32.depth_stencil.depth_bounds_test);
        assert_eq!(
            d32.depth_stencil.depth_compare,
            vk::CompareOp::GREATER_OR_EQUAL
        );
        assert!(d32.depth_stencil.stencil.is_none());
        assert_eq!(d32.stencil_format, vk::Format::UNDEFINED);
        // D32_FLOAT_S8X24: both.
        let d32s8 = key(&s, &[28], 20).unwrap();
        assert!(d32s8.depth_stencil.stencil.is_some());
        assert_eq!(d32s8.depth_format, vk::Format::D32_SFLOAT_S8_UINT);
        assert_eq!(d32s8.stencil_format, vk::Format::D32_SFLOAT_S8_UINT);
        // A depth test off keeps no write and always passes.
        s.depth.depth_enable = 0;
        let off = key(&s, &[28], 40).unwrap();
        assert!(!off.depth_stencil.depth_test && !off.depth_stencil.depth_write);
        assert_eq!(off.depth_stencil.depth_compare, vk::CompareOp::ALWAYS);
        // The numbering.
        let compare = [
            vk::CompareOp::NEVER,
            vk::CompareOp::LESS,
            vk::CompareOp::EQUAL,
            vk::CompareOp::LESS_OR_EQUAL,
            vk::CompareOp::GREATER,
            vk::CompareOp::NOT_EQUAL,
            vk::CompareOp::GREATER_OR_EQUAL,
            vk::CompareOp::ALWAYS,
        ];
        for (i, want) in compare.into_iter().enumerate() {
            assert_eq!(compare_op(i as u32 + 1), Ok(want));
        }
        assert!(compare_op(0).is_err() && compare_op(9).is_err());
        let ops = [
            vk::StencilOp::KEEP,
            vk::StencilOp::ZERO,
            vk::StencilOp::REPLACE,
            vk::StencilOp::INCREMENT_AND_CLAMP,
            vk::StencilOp::DECREMENT_AND_CLAMP,
            vk::StencilOp::INVERT,
            vk::StencilOp::INCREMENT_AND_WRAP,
            vk::StencilOp::DECREMENT_AND_WRAP,
        ];
        for (i, want) in ops.into_iter().enumerate() {
            assert_eq!(stencil_op(i as u32 + 1), Ok(want));
        }
        assert!(stencil_op(0).is_err() && stencil_op(9).is_err());
    }

    // P4, vk-lead 12-02: primitive topology types map to a class (the
    // console's rectangles and quads are triangles; rectangles also flag
    // the geometry stage), and cull, fill and strip cut to theirs.
    #[test]
    fn vk_cpu_topology_cull_fill_and_strip_cut_map() {
        let class = |t| {
            let mut s = PsoState::default();
            s.topology = t;
            key(&s, &[28], 0).map(|k| (k.topology_class, k.rect_list))
        };
        use vk::PrimitiveTopology as T;
        assert_eq!(class(0), Ok((T::TRIANGLE_LIST, false)));
        assert_eq!(class(1), Ok((T::POINT_LIST, false)));
        assert_eq!(class(2), Ok((T::LINE_LIST, false)));
        assert_eq!(class(3), Ok((T::TRIANGLE_LIST, false)));
        assert_eq!(class(4), Ok((T::PATCH_LIST, false)));
        assert_eq!(class(19), Ok((T::TRIANGLE_LIST, true)));
        assert_eq!(class(32), Ok((T::TRIANGLE_LIST, false)));
        assert!(class(5).is_err());
        let mut s = PsoState::default();
        for (cull, want) in [
            (1, vk::CullModeFlags::NONE),
            (2, vk::CullModeFlags::FRONT),
            (3, vk::CullModeFlags::BACK),
        ] {
            s.raster.cull_mode = cull;
            assert_eq!(key(&s, &[28], 0).unwrap().raster.cull, want);
        }
        s.raster.cull_mode = 4;
        assert!(key(&s, &[28], 0).is_err());
        s.raster.cull_mode = 3;
        s.raster.fill_mode = 2;
        assert!(key(&s, &[28], 0).unwrap().raster.fill_wireframe);
        s.raster.fill_mode = 1;
        assert!(key(&s, &[28], 0).is_err(), "no such fill mode");
        s.raster.fill_mode = 3;
        // No bias at all is no bias; any part of one is one (the integer bias as a float).
        assert_eq!(key(&s, &[28], 0).unwrap().raster.depth_bias, None);
        s.raster.slope_scaled_depth_bias = 1.0;
        assert_eq!(
            key(&s, &[28], 0).unwrap().raster.depth_bias,
            Some((0, 0, 1.0f32.to_bits()))
        );
        s.strip_cut = 2;
        assert!(key(&s, &[28], 0).unwrap().strip_cut);
        s.strip_cut = 0;
        assert!(!key(&s, &[28], 0).unwrap().strip_cut);
    }

    // P4, vk-lead 12-02: an input layout's vertex input has the host's
    // offsets (append-aligned after the slot's previous element), per-instance
    // classes and step rates, and the shader's own locations, read from the
    // vertex shader's input signature by semantic (else the element's place).
    #[test]
    fn vk_cpu_vertex_input_has_offsets_and_signature_locations() {
        let input = |name: &str, index, format, slot, offset| InputElement {
            name: name.as_bytes().to_vec(),
            index,
            format,
            slot,
            offset,
            class: 0,
            step_rate: 0,
        };
        let inputs = vec![
            input("BLENDINDICES", 0, 42, 1, 0),
            input("POSITION", 0, 16, 0, u32::MAX),
            input("NORMAL", 0, 6, 0, u32::MAX),
        ];
        // The vertex shader of the card tests declares POSITION (register 0)
        // and BLENDINDICES (register 1): the elements are in the other order.
        let vs = hex(VS_DXIL);
        assert_eq!(
            locations(Some(&vs), &inputs),
            [1, 0, 2],
            "NORMAL is not in it: its place"
        );
        assert_eq!(locations(None, &inputs), [0, 1, 2]);
        assert_eq!(
            locations(Some(&[1, 2, 3]), &inputs),
            [0, 1, 2],
            "not a container"
        );
        // The semantic index counts.
        let mut other = inputs.clone();
        other[1].index = 1;
        assert_eq!(locations(Some(&vs), &other), [1, 1, 2]);
        let attrs = vertex_input(&inputs, &[1, 0, 2]).unwrap();
        assert_eq!(
            attrs
                .iter()
                .map(|a| (a.location, a.binding, a.offset, a.format))
                .collect::<Vec<_>>(),
            [
                (1, 1, 0, vk::Format::R32_UINT),
                (0, 0, 0, vk::Format::R32G32_SFLOAT),
                (2, 0, 8, vk::Format::R32G32B32_SFLOAT),
            ]
        );
        let mut per_instance = input("INSTANCE", 0, 6, 2, 4);
        per_instance.class = 1;
        per_instance.step_rate = 0;
        let attrs = vertex_input(&[per_instance.clone()], &[]).unwrap();
        assert_eq!(
            (attrs[0].offset, attrs[0].per_instance, attrs[0].divisor),
            (4, true, 1)
        );
        per_instance.step_rate = 3;
        assert_eq!(vertex_input(&[per_instance], &[]).unwrap()[0].divisor, 3);
        assert!(vertex_input(&[input("X", 0, 0xfff, 0, 0)], &[]).is_err());
    }

    // P4, vk-lead 12-02: an immediate sampler's D3D12 description becomes the
    // Vulkan sampler (filters from the filter's bits, a comparison filter's
    // comparison, min and max reductions, anisotropy only when asked for).
    #[test]
    fn vk_cpu_static_samplers_map_d3d12_filters_and_modes() {
        let base = StaticSampler {
            filter: 0,
            address: [1, 2, 3],
            mip_lod_bias: 0.5,
            max_anisotropy: 8,
            comparison: 4,
            border: 2,
            min_lod: 1.0,
            max_lod: 5.25,
        };
        let d = sampler_desc(&base).unwrap();
        assert_eq!(
            (d.mag, d.min, d.mip),
            (
                vk::Filter::NEAREST,
                vk::Filter::NEAREST,
                vk::SamplerMipmapMode::NEAREST
            )
        );
        assert_eq!(
            d.address,
            [
                vk::SamplerAddressMode::REPEAT,
                vk::SamplerAddressMode::MIRRORED_REPEAT,
                vk::SamplerAddressMode::CLAMP_TO_EDGE
            ]
        );
        assert_eq!(
            d.max_anisotropy, 1,
            "the count is for anisotropic filters only"
        );
        assert_eq!(d.compare, None);
        assert_eq!(d.border, vk::BorderColor::FLOAT_OPAQUE_WHITE);
        assert_eq!(
            (d.mip_bias, d.min_lod, d.max_lod),
            (0.5f32.to_bits(), 1.0f32.to_bits(), 5.25f32.to_bits())
        );
        assert_eq!(d.reduction, vk::SamplerReductionMode::WEIGHTED_AVERAGE);
        // Bit 2 is the magnification, bit 4 the minification, bit 0 the mip filter.
        let f = |filter| sampler_desc(&StaticSampler { filter, ..base }).unwrap();
        assert_eq!(f(0x04).mag, vk::Filter::LINEAR);
        assert_eq!(f(0x04).min, vk::Filter::NEAREST);
        assert_eq!(f(0x10).min, vk::Filter::LINEAR);
        assert_eq!(f(0x01).mip, vk::SamplerMipmapMode::LINEAR);
        // The anisotropic filter, with its count.
        let a = f(0x55);
        assert_eq!(
            (a.mag, a.min, a.mip, a.max_anisotropy),
            (
                vk::Filter::LINEAR,
                vk::Filter::LINEAR,
                vk::SamplerMipmapMode::LINEAR,
                8
            )
        );
        // A comparison filter (0x80 on the filter's bits) compares, with its function.
        assert_eq!(f(0x95).compare, Some(vk::CompareOp::LESS_OR_EQUAL));
        // Minimum and maximum reductions.
        assert_eq!(f(0x115).reduction, vk::SamplerReductionMode::MIN);
        assert_eq!(f(0x195).reduction, vk::SamplerReductionMode::MAX);
        assert_eq!(f(0x115).compare, None);
        // The address modes and border colours.
        let address = |a| {
            sampler_desc(&StaticSampler {
                address: [a, 1, 1],
                ..base
            })
            .map(|d| d.address[0])
        };
        assert_eq!(address(4), Ok(vk::SamplerAddressMode::CLAMP_TO_BORDER));
        assert_eq!(address(5), Ok(vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE));
        assert!(address(0).is_err() && address(6).is_err());
        for (b, want) in [
            (0, vk::BorderColor::FLOAT_TRANSPARENT_BLACK),
            (1, vk::BorderColor::FLOAT_OPAQUE_BLACK),
            (2, vk::BorderColor::FLOAT_OPAQUE_WHITE),
            (3, vk::BorderColor::INT_OPAQUE_BLACK),
            (4, vk::BorderColor::INT_OPAQUE_WHITE),
        ] {
            assert_eq!(
                sampler_desc(&StaticSampler { border: b, ..base })
                    .unwrap()
                    .border,
                want
            );
        }
        assert!(sampler_desc(&StaticSampler { border: 5, ..base }).is_err());
    }

    // --- under vk, on the card ---------------------------------------------------------------

    /// Runs the test in a child with the vk backend (latched once per
    /// process). `true` in the child, where the test does its work. Run
    /// through `gpu-test.sh` (it sets `VICTORY_GPU_LOCK`, which the child inherits).
    fn in_vk(name: &str) -> bool {
        if crate::backend::selected() == crate::backend::Backend::Vk {
            return true;
        }
        crate::test_child::run_in_child(
            "vkpipe",
            &["vkpipe::tests::gpu_vk_"],
            &[("VICTORY_BACKEND", "vk"), ("VICTORY_VK_VVL", "1")],
            &format!("{name}: the backend is chosen once per process"),
        );
        false
    }

    fn backend() -> &'static Backend {
        crate::backend::vk().expect("the vk backend is made in the child")
    }

    /// The validation layer saw nothing wrong.
    fn vvl_clean() {
        let (errors, _warnings, first) = victory_vk::device::take_messages();
        assert_eq!(errors, 0, "validation errors: {first:?}");
    }

    /// The pipeline of `t`, waited for on another thread: a hang fails the test.
    fn made(b: &'static Backend, t: Ticket) -> Result<Pipeline, String> {
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(b.compile.wait(t).map_err(|e| e.to_string()));
        });
        let start = Instant::now();
        rx.recv_timeout(Duration::from_secs(120))
            .map_err(|_| format!("no pipeline after {:?}", start.elapsed()))?
    }

    fn release(o: This) -> u32 {
        slot::<extern "system" fn(This) -> u32>(o, 0x10)(o)
    }

    /// The translation of a shader of `stage` that reads `user_words`
    /// words of user data and the root UAVs `uavs`.
    fn host(
        stage: HwStage,
        dxil: Vec<u8>,
        user_words: u32,
        uavs: Vec<u8>,
        static_samplers: Vec<StaticSampler>,
    ) -> Translated {
        Translated {
            host: HostShader {
                stage,
                dxil,
                user_data: (0..user_words)
                    .map(|index| UserData {
                        index,
                        slot: 0,
                        root: RootType::Constants,
                        dword: index,
                    })
                    .collect(),
                samplers: Vec::new(),
                static_samplers,
                root_cbvs: Vec::new(),
                root_srvs: Vec::new(),
                root_uavs: uavs,
                root_indexed_views: Vec::new(),
                record_srvs: Vec::new(),
                half_views: Vec::new(),
            },
            used: Vec::new(),
            stores: true,
        }
    }

    fn compute_pso(container: &[u8]) -> This {
        let head = ComputeHead {
            root: std::ptr::null(),
            stage: Bytecode {
                code: container.as_ptr(),
                size: container.len(),
            },
        };
        let mut p: This = std::ptr::null();
        assert_eq!(
            create_compute(std::ptr::null(), &head, &PIPELINE_IIDS[0], &mut p),
            S_OK
        );
        p
    }

    // P4, vk-lead 12-02: a compute PSO made through the entry point is
    // translated at once (DXIL to SPIR-V under the root layout of its
    // translation: one bounded root UAV, four user-data words, an immediate
    // sampler's slot and base word) and its pipeline is asked of the pool at
    // create; the same shader again is the same ticket; a shader that does not
    // translate leaves a refused PSO, not a panic. VVL clean.
    #[test]
    fn gpu_vk_compute_pso_translates_at_create_and_makes_its_pipeline() {
        if !in_vk("gpu_vk_compute_pso_translates_at_create_and_makes_its_pipeline") {
            return;
        }
        let b = backend();
        let container =
            b"p4 test container: compute, one root UAV and an immediate sampler".to_vec();
        let sampler = StaticSampler {
            filter: 0x55,
            address: [1, 3, 3],
            mip_lod_bias: 0.0,
            max_anisotropy: 4,
            comparison: 8,
            border: 0,
            min_lod: 0.0,
            max_lod: 8.0,
        };
        prime_translation(
            "compute",
            &container,
            host(HwStage::Cs, hex(CS_DXIL), 2, vec![0], vec![sampler]),
        );
        let p = compute_pso(&container);
        let pso = vk_of(p).expect("a vk PSO under vk");
        let ticket = pso
            .compute_ticket()
            .unwrap_or_else(|| panic!("no compute ticket: {:?}", pso.refused()));
        let root = pso.compute_root().expect("its root layout");
        assert_eq!(root.root_views, [(0, RootViewKind::Uav)]);
        assert_eq!(
            (root.user_data_words, root.push_base, root.bounded),
            (4, 0, 1)
        );
        assert_eq!(root.static_samplers.len(), 1);
        assert_eq!(root.static_samplers[0].0, 0, "s0");
        let m = made(b, ticket).expect("the compute pipeline");
        assert_eq!(m.bind_point, vk::PipelineBindPoint::COMPUTE);
        assert_eq!(
            m.push[Stage::Compute as usize],
            StagePush {
                base: 0,
                root_views: 1,
                user_words: 4,
                bounded: 1,
                rooms: 0,
                rooms_at: 0,
            }
        );
        // 8 (the address) + 16 (user data) + 4 (the static base word), rounded to 16.
        assert_eq!(m.push_bytes, 32);
        assert!(m.robust, "a bounded root view makes the stage robust");

        // The same shader in another PSO: the same translation, the same ticket,
        // and the immediate sampler keeps its slot.
        let q = compute_pso(&container);
        let again = vk_of(q).expect("a vk PSO");
        assert_eq!(again.compute_ticket(), Some(ticket));
        assert_eq!(
            again.compute_root().map(|r| r.static_samplers.clone()),
            Some(root.static_samplers.clone())
        );

        // A shader that is no container: no ticket, and why.
        let r = compute_pso(b"p4 test container: not a console shader");
        let refused = vk_of(r).expect("a vk PSO");
        assert_eq!(refused.compute_ticket(), None);
        assert!(
            refused
                .refused()
                .is_some_and(|why| why.contains("does not translate")),
            "{:?}",
            refused.refused()
        );
        vvl_clean();
        for o in [p, q, r] {
            assert_eq!(release(o), 0);
        }
    }

    // P4, vk-lead 12-02: a graphics PSO from a stream keeps its translated
    // stages (vertex, then pixel at its own place in the push block) and its
    // state, with no pipeline yet; `graphics` asks the pool once per distinct
    // set of bound formats, returns the cached ticket for a repeat, and the
    // pipelines it gets are made (VVL clean, with the input locations of the
    // vertex shader's signature). A plain description keeps no state.
    #[test]
    fn gpu_vk_graphics_pso_keeps_its_stages_and_asks_per_format_set() {
        if !in_vk("gpu_vk_graphics_pso_keeps_its_stages_and_asks_per_format_set") {
            return;
        }
        backend();
        let (vs, ps) = (
            b"p4 test container: vertex, POSITION and BLENDINDICES".to_vec(),
            b"p4 test container: pixel".to_vec(),
        );
        prime_translation(
            "vertex",
            &vs,
            host(HwStage::Vs, hex(VS_DXIL), 1, vec![], vec![]),
        );
        prime_translation(
            "pixel",
            &ps,
            host(HwStage::Ps, hex(PS_DXIL), 1, vec![], vec![]),
        );
        // The vertex shader reads POSITION (register 0) and BLENDINDICES
        // (register 1); the layout lists them the other way round.
        let elements = [
            element(b"BLENDINDICES\0", 0, 42, 1, 0),
            element(b"POSITION\0", 0, 16, 0, u32::MAX),
        ];
        let stream = rich_stream(&elements, &[(1, bytecode(&vs)), (2, bytecode(&ps))], false);
        let desc = StreamDesc {
            size: stream.len(),
            stream: stream.as_ptr(),
        };
        let mut p: This = std::ptr::null();
        assert_eq!(
            create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p),
            S_OK
        );
        let pso = vk_of(p).expect("a vk PSO under vk");
        assert!(pso.refused().is_none(), "{:?}", pso.refused());
        let stages = pso.stages();
        assert_eq!(
            stages.iter().map(|s| s.stage).collect::<Vec<_>>(),
            [Stage::Vertex, Stage::Pixel]
        );
        // Each stage at its own place: 4 words of user data (16 bytes) each.
        assert_eq!(
            stages.iter().map(|s| s.root.push_base).collect::<Vec<_>>(),
            [0, 16]
        );
        assert!(
            stages
                .iter()
                .all(|s| !s.spirv.get().unwrap().words.is_empty())
        );
        assert_ne!(stages[0].hash, stages[1].hash);
        let state = pso.state().expect("the stream's state");
        assert_eq!(state.inputs.len(), 2);
        assert_eq!(pso.pool_asks(), 0, "no pipeline before a draw");

        let rgba = graphics(pso, &[28], 0, 1, false).expect("a ticket");
        let float = graphics(pso, &[10], 0, 1, false).expect("a ticket");
        assert_ne!(rgba, float, "another format, another pipeline");
        assert_eq!(pso.pool_asks(), 2);
        assert_eq!(
            graphics(pso, &[28], 0, 1, false),
            Ok(rgba),
            "the repeat is cached"
        );
        assert_eq!(
            graphics(pso, &[28, 0, 0], 0, 1, false),
            Ok(rgba),
            "empty trailing slots are none"
        );
        assert_eq!(pso.pool_asks(), 2, "and the pool is not asked again");
        let with_depth = graphics(pso, &[28], 40, 1, false).expect("a ticket");
        assert!(with_depth != rgba && with_depth != float);
        assert_eq!(pso.pool_asks(), 3);

        for t in [rgba, float, with_depth] {
            let m = made(pso.backend(), t).unwrap_or_else(|e| panic!("{e}"));
            assert_eq!(m.bind_point, vk::PipelineBindPoint::GRAPHICS);
            assert_eq!(m.push[Stage::Pixel as usize].base, 16);
            assert_eq!(m.push[Stage::Vertex as usize].base, 0);
            assert_eq!(m.push_bytes, 32);
        }
        // A format with no Vulkan one is refused, and nothing is asked.
        assert!(graphics(pso, &[0xfff], 0, 1, false).is_err());
        assert_eq!(pso.pool_asks(), 3);

        // The plain description carries no state: its stages are kept, no pipeline.
        let head = GraphicsHead {
            root: std::ptr::null(),
            stages: [
                Bytecode {
                    code: vs.as_ptr(),
                    size: vs.len(),
                },
                Bytecode {
                    code: ps.as_ptr(),
                    size: ps.len(),
                },
                Bytecode {
                    code: std::ptr::null(),
                    size: 0,
                },
                Bytecode {
                    code: std::ptr::null(),
                    size: 0,
                },
                Bytecode {
                    code: std::ptr::null(),
                    size: 0,
                },
            ],
        };
        let mut plain: This = std::ptr::null();
        assert_eq!(
            create_graphics(std::ptr::null(), &head, &PIPELINE_IIDS[0], &mut plain),
            S_OK
        );
        let kept = vk_of(plain).expect("a vk PSO");
        assert_eq!(kept.stages().len(), 2);
        assert!(
            graphics(kept, &[28], 0, 1, false).is_err_and(|why| why.contains("plain description"))
        );
        vvl_clean();
        for o in [p, plain] {
            assert_eq!(release(o), 0);
        }
    }
}

#[cfg(test)]
mod h23_tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::{Bound, BoundKey, RecentTicket};
    use victory_vk::shader::pipeline::Ticket;

    fn bound(colors: &[u32], depth: u32, samples: u32, rects: bool) -> Bound {
        Bound::new(colors, depth, samples).with_rects(rects)
    }

    // H23: the lock-free key gives equal words exactly when the bounds the
    // `tickets` map is keyed by are equal (trailing empty slots, sample count
    // 0 and 1, more than 8 slots, the rectangle flag).
    #[test]
    fn vk_cpu_h23_bound_words_are_equal_exactly_when_bounds_are() {
        let cases: Vec<(Vec<u32>, u32, u32, bool)> = vec![
            (vec![], 0, 0, false),
            (vec![], 0, 1, false),
            (vec![0], 0, 1, false),
            (vec![0, 0, 0], 0, 1, false),
            (vec![28], 0, 1, false),
            (vec![28, 0], 0, 1, false),
            (vec![28, 0, 0, 0, 0, 0, 0, 0], 0, 1, false),
            (vec![28, 0, 0, 0, 0, 0, 0, 0, 5], 0, 1, false),
            (vec![28, 0, 0, 0, 0, 0, 0, 0, 0], 0, 1, false),
            (vec![0, 28], 0, 1, false),
            (vec![28, 10], 0, 1, false),
            (vec![28, 10], 40, 1, false),
            (vec![28, 10], 40, 4, false),
            (vec![28, 10], 40, 4, true),
            (vec![10, 28], 40, 4, true),
            (vec![1, 2, 3, 4, 5, 6, 7, 8], 45, 8, false),
            (vec![1, 2, 3, 4, 5, 6, 7, 8, 9], 45, 8, false),
            (vec![1, 2, 3, 4, 5, 6, 7, 0], 45, 8, false),
        ];
        for a in &cases {
            for b in &cases {
                let ba = bound(&a.0, a.1, a.2, a.3);
                let bb = bound(&b.0, b.1, b.2, b.3);
                let wa = Bound::key_words(&a.0, a.1, a.2, a.3);
                let wb = Bound::key_words(&b.0, b.1, b.2, b.3);
                assert_eq!(ba == bb, wa == wb, "{a:?} against {b:?}");
            }
        }
    }

    #[test]
    fn vk_cpu_h23_recent_ticket_gives_only_the_pair_it_keeps() {
        let r = RecentTicket::default();
        let k1 = Bound::key_words(&[28], 40, 1, false);
        let k2 = Bound::key_words(&[28], 40, 4, false);
        assert_eq!(r.get(&k1), None, "empty");
        r.put(&k1, Ticket(7));
        assert_eq!(r.get(&k1), Some(Ticket(7)));
        assert_eq!(r.get(&k2), None);
        r.put(&k1, Ticket(7));
        r.put(&k2, Ticket(9));
        assert_eq!(r.get(&k1), None, "replaced");
        assert_eq!(r.get(&k2), Some(Ticket(9)));
    }

    // Readers on other threads see either nothing or a pair the writer put,
    // never one key with another's ticket (each key's ticket is its first
    // word, so a torn read would show as a mismatch).
    #[test]
    fn vk_cpu_h23_recent_ticket_reads_are_never_torn() {
        let r = Arc::new(RecentTicket::default());
        let stop = Arc::new(AtomicBool::new(false));
        let keys: Vec<BoundKey> = (1..=16u32)
            .map(|i| Bound::key_words(&[i, i + 1, i + 2], i * 3, 1 + (i % 4), i % 2 == 0))
            .collect();
        let readers: Vec<_> = (0..3)
            .map(|_| {
                let (r, stop, keys) = (r.clone(), stop.clone(), keys.clone());
                std::thread::spawn(move || {
                    let mut hits = 0u64;
                    while !stop.load(Ordering::Relaxed) {
                        for k in &keys {
                            if let Some(t) = r.get(k) {
                                assert_eq!(t, Ticket(u64::from(k[0])), "torn pair");
                                hits += 1;
                            }
                        }
                    }
                    hits
                })
            })
            .collect();
        for round in 0..20_000usize {
            let k = &keys[round % keys.len()];
            r.put(k, Ticket(u64::from(k[0])));
        }
        stop.store(true, Ordering::Relaxed);
        for h in readers {
            h.join().expect("a reader saw a torn pair");
        }
    }

    // H23 bench (`--ignored`, release; CPU only): one PSO's ticket for one format set, as a
    // draw whose list caches missed asks it, by the lock-free pair against the path before it
    // (a `Bound`, the PSO's mutex, the hashed map), on 1 and on 6 threads at once.
    #[test]
    #[ignore]
    fn serial_vk_cpu_h23_bench_recent_ticket() {
        use std::collections::HashMap;
        use std::sync::Mutex;
        let colors = [28u32, 10, 0, 0];
        let (depth, samples) = (40u32, 1u32);
        let map: Mutex<HashMap<Bound, Ticket>> = Mutex::new(HashMap::new());
        map.lock()
            .unwrap()
            .insert(bound(&colors, depth, samples, false), Ticket(5));
        let recent = RecentTicket::default();
        recent.put(&Bound::key_words(&colors, depth, samples, false), Ticket(5));
        let (map, recent) = (Arc::new(map), Arc::new(recent));
        const N: u64 = 2_000_000;
        for threads in [1usize, 6] {
            let run = |locked: bool| {
                let t0 = std::time::Instant::now();
                let hs: Vec<_> = (0..threads)
                    .map(|_| {
                        let (map, recent) = (map.clone(), recent.clone());
                        std::thread::spawn(move || {
                            let mut acc = 0u64;
                            for _ in 0..N {
                                let c = std::hint::black_box(&colors);
                                let t = if locked {
                                    let b = Bound::new(c, depth, samples).with_rects(false);
                                    *map.lock().unwrap().get(&b).unwrap()
                                } else {
                                    let w = Bound::key_words(c, depth, samples, false);
                                    recent.get(&w).unwrap()
                                };
                                acc = acc.wrapping_add(t.0);
                            }
                            acc
                        })
                    })
                    .collect();
                for h in hs {
                    assert_eq!(h.join().unwrap(), 5 * N);
                }
                t0.elapsed().as_nanos() as f64 / N as f64
            };
            let (locked, free) = (run(true), run(false));
            eprintln!(
                "h23 bench {threads} thread(s): mutex+alloc+hash {locked:.1} ns/ask, lock-free {free:.1} ns/ask (wall per ask per thread)"
            );
        }
    }
}
