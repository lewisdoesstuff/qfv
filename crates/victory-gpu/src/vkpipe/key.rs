//! The title's state as a Vulkan pipeline key: every enumerator mapped, and
//! what D3D12 says of slots a pipeline does not declare.

use super::*;

fn unknown<T>(what: &str, v: u32) -> Result<T, Why> {
    Err(format!("{what} {v} has no Vulkan equivalent"))
}

/// `D3D12_BLEND`.
pub(super) fn blend_factor(v: u32) -> Result<vk::BlendFactor, Why> {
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
pub(super) fn blend_op(v: u32) -> Result<vk::BlendOp, Why> {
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
pub(super) fn logic_op(v: u32) -> Result<vk::LogicOp, Why> {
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
pub(super) fn compare_op(v: u32) -> Result<vk::CompareOp, Why> {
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
pub(super) fn stencil_op(v: u32) -> Result<vk::StencilOp, Why> {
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
pub(super) fn blend_off() -> Blend {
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
pub(super) fn blend_unwritten() -> Blend {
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
pub(super) fn topology_class(v: u32) -> Result<(vk::PrimitiveTopology, bool), Why> {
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
pub(super) fn vertex_input(
    inputs: &[InputElement],
    locations: &[u32],
) -> Result<Vec<VertexAttr>, Why> {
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
