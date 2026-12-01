//! Host pipelines for title pipelines (decision 0007, step 3): the
//! title's graphics state with the translated shaders, under a root
//! signature of our own that the translated shaders' bindings define
//! (`victory_shader::emit`): per stage one block of root constants for the
//! user data, root views for the title's root views, static samplers for
//! the immediate samplers, and directly indexed heaps.

use std::ffi::{CStr, CString};
use std::sync::Arc;

use victory_shader::emit::{ROOT_CBV_SPACE, SAMPLER_SPACE, USER_DATA_SPACE};
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::PCSTR;

use super::{Shader, Translated};
use crate::host::host;

/// A stream's graphics state, owned (the title's stream lives only for the
/// creation call). Subobjects the stream leaves out keep D3D12's defaults.
pub(crate) struct GraphicsState {
    blend: D3D12_BLEND_DESC,
    /// The title's own blend state, kept when
    /// [`GraphicsState::integer_targets_do_not_blend`] changed `blend`: the
    /// state for other target formats starts from it
    /// ([`GraphicsState::with_formats`]). Not part of
    /// [`GraphicsState::describe`].
    blend_as_given: Option<D3D12_BLEND_DESC>,
    sample_mask: u32,
    rasterizer: D3D12_RASTERIZER_DESC,
    depth: D3D12_DEPTH_STENCIL_DESC,
    depth_bounds: bool,
    /// Input elements, their names pointing into `names`.
    inputs: Vec<D3D12_INPUT_ELEMENT_DESC>,
    names: Vec<CString>,
    strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE,
    pub(crate) topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE,
    pub(crate) targets: D3D12_RT_FORMAT_ARRAY,
    depth_format: DXGI_FORMAT,
    samples: DXGI_SAMPLE_DESC,
}

impl Default for GraphicsState {
    fn default() -> Self {
        let target = D3D12_RENDER_TARGET_BLEND_DESC {
            SrcBlend: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_ZERO,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_ZERO,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            LogicOp: D3D12_LOGIC_OP_NOOP,
            RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
            ..Default::default()
        };
        let keep = D3D12_DEPTH_STENCILOP_DESC {
            StencilFailOp: D3D12_STENCIL_OP_KEEP,
            StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
            StencilPassOp: D3D12_STENCIL_OP_KEEP,
            StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
        };
        GraphicsState {
            blend: D3D12_BLEND_DESC {
                RenderTarget: [target; 8],
                ..Default::default()
            },
            blend_as_given: None,
            sample_mask: u32::MAX,
            rasterizer: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_BACK,
                DepthClipEnable: true.into(),
                ..Default::default()
            },
            depth: D3D12_DEPTH_STENCIL_DESC {
                DepthEnable: true.into(),
                DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                DepthFunc: D3D12_COMPARISON_FUNC_LESS,
                StencilReadMask: 0xff,
                StencilWriteMask: 0xff,
                FrontFace: keep,
                BackFace: keep,
                ..Default::default()
            },
            depth_bounds: false,
            inputs: Vec::new(),
            names: Vec::new(),
            strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED,
            topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED,
            targets: D3D12_RT_FORMAT_ARRAY::default(),
            depth_format: DXGI_FORMAT_UNKNOWN,
            samples: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
        }
    }
}

#[cfg(test)]
impl GraphicsState {
    /// A state that declares one render target, of format `format` (tests).
    pub(crate) fn declaring(format: i32) -> Self {
        let mut g = Self::default();
        g.targets.NumRenderTargets = 1;
        g.targets.RTFormats[0] = DXGI_FORMAT(format);
        g
    }
}

/// Whether a render target of `format` holds integers (`_UINT`, `_SINT`):
/// the host does not blend into those.
fn integer_target(format: DXGI_FORMAT) -> bool {
    matches!(
        format,
        DXGI_FORMAT_R32G32B32A32_UINT
            | DXGI_FORMAT_R32G32B32A32_SINT
            | DXGI_FORMAT_R32G32B32_UINT
            | DXGI_FORMAT_R32G32B32_SINT
            | DXGI_FORMAT_R16G16B16A16_UINT
            | DXGI_FORMAT_R16G16B16A16_SINT
            | DXGI_FORMAT_R32G32_UINT
            | DXGI_FORMAT_R32G32_SINT
            | DXGI_FORMAT_R10G10B10A2_UINT
            | DXGI_FORMAT_R8G8B8A8_UINT
            | DXGI_FORMAT_R8G8B8A8_SINT
            | DXGI_FORMAT_R16G16_UINT
            | DXGI_FORMAT_R16G16_SINT
            | DXGI_FORMAT_R32_UINT
            | DXGI_FORMAT_R32_SINT
            | DXGI_FORMAT_R8G8_UINT
            | DXGI_FORMAT_R8G8_SINT
            | DXGI_FORMAT_R16_UINT
            | DXGI_FORMAT_R16_SINT
            | DXGI_FORMAT_R8_UINT
            | DXGI_FORMAT_R8_SINT
    )
}

/// The formats of what a draw draws into, as the host has them: the eight
/// render targets (0 where there is none), then depth (0 for none).
pub(crate) type TargetFormats = [u32; 9];

/// Whether a draw into views of the formats `bound` cannot go to the host
/// with a pipeline that declares `declared`: a bound view, colour or depth,
/// has another format than the pipeline names for its slot (or the pipeline
/// names none). On the console the format is the view's, and the title
/// draws so (run 289: a pipeline declaring R10G10B10A2_UNORM into an
/// R11G11B10_FLOAT target); on the host that draw is an invalid call (the
/// debug layer's message 613 for a render target), undefined without the
/// layer. ONLY that case, which is the one measured: a render target slot
/// for which the pipeline declares a format AND a view of another format
/// is bound. A slot nothing is bound to does not count; nor does a view
/// in a slot the pipeline declares nothing for (the host takes that draw:
/// nothing is written there, and a pipeline made to write there would
/// leave the target undefined); nor the depth view (the debug layer named
/// no depth mismatch in 3,100 frames of run 289, and a depth texture's
/// own format can be a typeless one no pipeline may declare).
pub(crate) fn formats_differ(declared: &TargetFormats, bound: &TargetFormats) -> bool {
    declared[..8]
        .iter()
        .zip(&bound[..8])
        .any(|(&d, &b)| d != 0 && b != 0 && b != d)
}

/// The formats a pipeline for a draw into `bound` declares
/// ([`formats_differ`]): the title's own, but for the render target slots
/// it declares a format for and a view of another format is bound to,
/// which take the view's. The count of targets and the depth format stay
/// the title's.
pub(crate) fn formats_for(declared: &TargetFormats, bound: &TargetFormats) -> TargetFormats {
    let mut formats = *declared;
    for i in 0..8 {
        if declared[i] != 0 && bound[i] != 0 {
            formats[i] = bound[i];
        }
    }
    formats
}

impl GraphicsState {
    /// The formats the state declares ([`TargetFormats`]): nothing past its
    /// count of render targets.
    pub(crate) fn formats(&self) -> TargetFormats {
        let mut formats = [0; 9];
        let n = (self.targets.NumRenderTargets as usize).min(8);
        for (to, from) in formats.iter_mut().zip(&self.targets.RTFormats[..n]) {
            *to = from.0 as u32;
        }
        formats[8] = self.depth_format.0 as u32;
        formats
    }

    /// The same state for a draw into views of the formats `bound`
    /// ([`formats_differ`]): the render target and depth formats are the
    /// bound ones, the count reaches the last bound target, everything
    /// else is the title's. Blending starts from the title's own state and
    /// goes off for the targets that hold integers now. Its
    /// [`GraphicsState::describe`] differs from this state's (the formats
    /// are part of it), so its host pipeline has a name of its own in the
    /// library.
    pub(crate) fn with_formats(&self, bound: &TargetFormats) -> GraphicsState {
        let names = self.names.clone();
        let inputs: Vec<D3D12_INPUT_ELEMENT_DESC> = self
            .inputs
            .iter()
            .zip(&names)
            .map(|(e, name)| D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(name.as_ptr().cast()),
                ..*e
            })
            .collect();
        // (`bound` is what [`formats_for`] gives: the title's count of
        // targets and its depth format, other formats in some slots.)
        let mut targets = self.targets;
        let n = (targets.NumRenderTargets as usize).min(8);
        for (to, &from) in targets.RTFormats[..n].iter_mut().zip(bound) {
            *to = DXGI_FORMAT(from as i32);
        }
        let mut state = GraphicsState {
            blend: self.blend_as_given.unwrap_or(self.blend),
            blend_as_given: None,
            sample_mask: self.sample_mask,
            rasterizer: self.rasterizer,
            depth: self.depth,
            depth_bounds: self.depth_bounds,
            inputs,
            names,
            strip_cut: self.strip_cut,
            topology: self.topology,
            targets,
            depth_format: self.depth_format,
            samples: self.samples,
        };
        state.integer_targets_do_not_blend();
        state
    }

    /// Once the title's whole state is read: blending is off for the
    /// render targets that hold integers. The title leaves it on for them
    /// (the console's hardware does not blend integers, whatever the state
    /// says); on the host a pipeline with it on is an invalid call, which
    /// Direct3D's debug layer names (run 283: "The render target format at
    /// slot 2 is format (R8_UINT). This format does not support blending
    /// ... the Blend State indicates blending is enabled for this slot")
    /// and which is undefined without the layer. A state that has no such
    /// target is left as it is, bit for bit (its pipeline keeps its name in
    /// the library). True if the state was changed.
    pub(crate) fn integer_targets_do_not_blend(&mut self) -> bool {
        let n = (self.targets.NumRenderTargets as usize).min(8);
        let independent = self.blend.IndependentBlendEnable.as_bool();
        // The state of target `i` as the host reads it.
        let of = |i: usize| if independent { i } else { 0 };
        let wrong: Vec<usize> = (0..n)
            .filter(|&i| {
                integer_target(self.targets.RTFormats[i])
                    && self.blend.RenderTarget[of(i)].BlendEnable.as_bool()
            })
            .collect();
        if wrong.is_empty() {
            return false;
        }
        if self.blend_as_given.is_none() {
            self.blend_as_given = Some(self.blend);
        }
        if !independent {
            // One state for all targets: each gets its own copy of it.
            for i in 1..8 {
                self.blend.RenderTarget[i] = self.blend.RenderTarget[0];
            }
            self.blend.IndependentBlendEnable = true.into();
        }
        for i in wrong {
            self.blend.RenderTarget[i].BlendEnable = false.into();
        }
        true
    }

    /// Takes in one subobject of a stream: its type, then its data at +4
    /// (+8 for those holding pointers).
    ///
    /// # Safety
    /// `at` points at a whole subobject of type `kind`.
    pub(crate) unsafe fn read(&mut self, kind: u32, at: *const u8) {
        // SAFETY: the caller passes a whole subobject.
        unsafe {
            let data = at.add(4);
            match kind {
                8 => self.blend = data.cast::<D3D12_BLEND_DESC>().read_unaligned(),
                9 => self.sample_mask = data.cast::<u32>().read_unaligned(),
                10 => self.rasterizer = data.cast::<D3D12_RASTERIZER_DESC>().read_unaligned(),
                11 => {
                    self.depth = data.cast::<D3D12_DEPTH_STENCIL_DESC>().read_unaligned();
                    self.depth_bounds = false;
                }
                21 => {
                    let d = data.cast::<D3D12_DEPTH_STENCIL_DESC1>().read_unaligned();
                    self.depth_bounds = d.DepthBoundsTestEnable.as_bool();
                    self.depth = D3D12_DEPTH_STENCIL_DESC {
                        DepthEnable: d.DepthEnable,
                        DepthWriteMask: d.DepthWriteMask,
                        DepthFunc: d.DepthFunc,
                        StencilEnable: d.StencilEnable,
                        StencilReadMask: d.StencilReadMask,
                        StencilWriteMask: d.StencilWriteMask,
                        FrontFace: d.FrontFace,
                        BackFace: d.BackFace,
                    };
                }
                12 => {
                    let layout = at.add(8).cast::<D3D12_INPUT_LAYOUT_DESC>().read_unaligned();
                    if layout.pInputElementDescs.is_null() {
                        return;
                    }
                    let elements = std::slice::from_raw_parts(
                        layout.pInputElementDescs,
                        layout.NumElements as usize,
                    );
                    self.names = elements
                        .iter()
                        .map(|e| CStr::from_ptr(e.SemanticName.0.cast()).to_owned())
                        .collect();
                    self.inputs = elements
                        .iter()
                        .zip(&self.names)
                        .map(|(e, name)| D3D12_INPUT_ELEMENT_DESC {
                            SemanticName: PCSTR(name.as_ptr().cast()),
                            Format: DXGI_FORMAT(
                                crate::resource::pc_format(e.Format.0 as u32) as i32
                            ),
                            ..*e
                        })
                        .collect();
                }
                13 => {
                    self.strip_cut =
                        D3D12_INDEX_BUFFER_STRIP_CUT_VALUE(data.cast::<i32>().read_unaligned())
                }
                14 => {
                    self.topology =
                        D3D12_PRIMITIVE_TOPOLOGY_TYPE(data.cast::<i32>().read_unaligned())
                }
                15 => {
                    self.targets = data.cast::<D3D12_RT_FORMAT_ARRAY>().read_unaligned();
                    for f in &mut self.targets.RTFormats {
                        f.0 = crate::resource::target_format(crate::resource::pc_format(f.0 as u32))
                            as i32;
                    }
                }
                16 => {
                    let f = data.cast::<u32>().read_unaligned();
                    self.depth_format = DXGI_FORMAT(crate::resource::pc_format(f) as i32);
                }
                17 => self.samples = data.cast::<DXGI_SAMPLE_DESC>().read_unaligned(),
                _ => {}
            }
        }
    }

    /// The blend description the host takes. The console's colour blocks
    /// bypass blending on an integer target (its values are written as
    /// they come), but D3D12 refuses a pipeline that enables blending on
    /// one (E_INVALIDARG), so blending is off there. The vehicle windshield
    /// wiper mask (mesh f5e50eb2108c425b + pixel ce3f0432a08f1d35) blends
    /// with MAX into an R8_UINT target 2.
    pub(crate) fn host_blend(&self) -> D3D12_BLEND_DESC {
        let mut b = self.blend;
        let n = (self.targets.NumRenderTargets as usize).min(8);
        let integer = |i: usize| integer_format(self.targets.RTFormats[i]);
        let on = |b: &D3D12_BLEND_DESC, i: usize| {
            let t = if b.IndependentBlendEnable.as_bool() {
                i
            } else {
                0
            };
            b.RenderTarget[t].BlendEnable.as_bool()
        };
        if !(0..n).any(|i| integer(i) && on(&b, i)) {
            return b;
        }
        if !b.IndependentBlendEnable.as_bool() {
            // Target 0's blending stands for every target: each its own.
            b.RenderTarget = [b.RenderTarget[0]; 8];
            b.IndependentBlendEnable = true.into();
        }
        for i in (0..n).filter(|&i| integer(i)) {
            b.RenderTarget[i].BlendEnable = false.into();
        }
        b
    }

    /// Everything the state holds, as text: part of a pipeline's name in
    /// the library and of the key a title pipeline is started early by.
    pub(crate) fn describe(&self) -> String {
        let inputs: Vec<String> = self
            .inputs
            .iter()
            .zip(&self.names)
            .map(|(e, name)| {
                format!(
                    "{name:?} {} {} {} {} {} {}",
                    e.SemanticIndex,
                    e.Format.0,
                    e.InputSlot,
                    e.AlignedByteOffset,
                    e.InputSlotClass.0,
                    e.InstanceDataStepRate
                )
            })
            .collect();
        let bounds = if self.depth_bounds {
            " depth-bounds"
        } else {
            ""
        };
        format!(
            "{:?} {} {:?} {:?}{bounds} {inputs:?} {} {} {:?} {} {:?}",
            self.blend,
            self.sample_mask,
            self.rasterizer,
            self.depth,
            self.strip_cut.0,
            self.topology.0,
            self.targets,
            self.depth_format.0,
            self.samples
        )
    }

    /// Everything the state holds, as words (field by field: the structures
    /// have padding), for the record `victory warm` makes pipelines from
    /// (`library::record`). [`GraphicsState::decode`] gives back a state
    /// whose [`describe`](GraphicsState::describe) is the same.
    pub(crate) fn encode(&self) -> Vec<u32> {
        let mut w = vec![STATE_VERSION];
        let b = &self.blend;
        w.extend([
            b.AlphaToCoverageEnable.0 as u32,
            b.IndependentBlendEnable.0 as u32,
        ]);
        for t in &b.RenderTarget {
            w.extend([
                t.BlendEnable.0 as u32,
                t.LogicOpEnable.0 as u32,
                t.SrcBlend.0 as u32,
                t.DestBlend.0 as u32,
                t.BlendOp.0 as u32,
                t.SrcBlendAlpha.0 as u32,
                t.DestBlendAlpha.0 as u32,
                t.BlendOpAlpha.0 as u32,
                t.LogicOp.0 as u32,
                u32::from(t.RenderTargetWriteMask),
            ]);
        }
        w.push(self.sample_mask);
        let r = &self.rasterizer;
        w.extend([
            r.FillMode.0 as u32,
            r.CullMode.0 as u32,
            r.FrontCounterClockwise.0 as u32,
            r.DepthBias as u32,
            r.DepthBiasClamp.to_bits(),
            r.SlopeScaledDepthBias.to_bits(),
            r.DepthClipEnable.0 as u32,
            r.MultisampleEnable.0 as u32,
            r.AntialiasedLineEnable.0 as u32,
            r.ForcedSampleCount,
            r.ConservativeRaster.0 as u32,
        ]);
        let d = &self.depth;
        w.extend([
            d.DepthEnable.0 as u32,
            d.DepthWriteMask.0 as u32,
            d.DepthFunc.0 as u32,
            d.StencilEnable.0 as u32,
            u32::from(d.StencilReadMask),
            u32::from(d.StencilWriteMask),
        ]);
        for f in [&d.FrontFace, &d.BackFace] {
            w.extend([
                f.StencilFailOp.0 as u32,
                f.StencilDepthFailOp.0 as u32,
                f.StencilPassOp.0 as u32,
                f.StencilFunc.0 as u32,
            ]);
        }
        w.push(self.inputs.len() as u32);
        for (e, name) in self.inputs.iter().zip(&self.names) {
            let name = name.as_bytes();
            w.push(name.len() as u32);
            w.extend(name.chunks(4).map(|c| {
                let mut word = [0u8; 4];
                word[..c.len()].copy_from_slice(c);
                u32::from_le_bytes(word)
            }));
            w.extend([
                e.SemanticIndex,
                e.Format.0 as u32,
                e.InputSlot,
                e.AlignedByteOffset,
                e.InputSlotClass.0 as u32,
                e.InstanceDataStepRate,
            ]);
        }
        w.extend([self.strip_cut.0 as u32, self.topology.0 as u32]);
        w.extend(self.targets.RTFormats.iter().map(|f| f.0 as u32));
        w.extend([
            self.targets.NumRenderTargets,
            self.depth_format.0 as u32,
            self.samples.Count,
            self.samples.Quality,
        ]);
        // The depth bounds test (fork c96b4f2): one more word, only when on,
        // so records made before it still decode.
        if self.depth_bounds {
            w.push(1);
        }
        w
    }

    /// The state [`GraphicsState::encode`] wrote; `None` for words of
    /// another version, too few or too many.
    pub(crate) fn decode(words: &[u32]) -> Option<GraphicsState> {
        let mut at = 0usize;
        let mut next = || {
            let v = *words.get(at)?;
            at += 1;
            Some(v)
        };
        if next()? != STATE_VERSION {
            return None;
        }
        let mut g = GraphicsState::default();
        let bool_ = |v: u32| windows::core::BOOL(v as i32);
        g.blend.AlphaToCoverageEnable = bool_(next()?);
        g.blend.IndependentBlendEnable = bool_(next()?);
        for t in &mut g.blend.RenderTarget {
            t.BlendEnable = bool_(next()?);
            t.LogicOpEnable = bool_(next()?);
            t.SrcBlend = D3D12_BLEND(next()? as i32);
            t.DestBlend = D3D12_BLEND(next()? as i32);
            t.BlendOp = D3D12_BLEND_OP(next()? as i32);
            t.SrcBlendAlpha = D3D12_BLEND(next()? as i32);
            t.DestBlendAlpha = D3D12_BLEND(next()? as i32);
            t.BlendOpAlpha = D3D12_BLEND_OP(next()? as i32);
            t.LogicOp = D3D12_LOGIC_OP(next()? as i32);
            t.RenderTargetWriteMask = u8::try_from(next()?).ok()?;
        }
        g.sample_mask = next()?;
        let r = &mut g.rasterizer;
        r.FillMode = D3D12_FILL_MODE(next()? as i32);
        r.CullMode = D3D12_CULL_MODE(next()? as i32);
        r.FrontCounterClockwise = bool_(next()?);
        r.DepthBias = next()? as i32;
        r.DepthBiasClamp = f32::from_bits(next()?);
        r.SlopeScaledDepthBias = f32::from_bits(next()?);
        r.DepthClipEnable = bool_(next()?);
        r.MultisampleEnable = bool_(next()?);
        r.AntialiasedLineEnable = bool_(next()?);
        r.ForcedSampleCount = next()?;
        r.ConservativeRaster = D3D12_CONSERVATIVE_RASTERIZATION_MODE(next()? as i32);
        let d = &mut g.depth;
        d.DepthEnable = bool_(next()?);
        d.DepthWriteMask = D3D12_DEPTH_WRITE_MASK(next()? as i32);
        d.DepthFunc = D3D12_COMPARISON_FUNC(next()? as i32);
        d.StencilEnable = bool_(next()?);
        d.StencilReadMask = u8::try_from(next()?).ok()?;
        d.StencilWriteMask = u8::try_from(next()?).ok()?;
        for f in [&mut d.FrontFace, &mut d.BackFace] {
            f.StencilFailOp = D3D12_STENCIL_OP(next()? as i32);
            f.StencilDepthFailOp = D3D12_STENCIL_OP(next()? as i32);
            f.StencilPassOp = D3D12_STENCIL_OP(next()? as i32);
            f.StencilFunc = D3D12_COMPARISON_FUNC(next()? as i32);
        }
        let inputs = next()? as usize;
        if inputs > 64 {
            return None;
        }
        let mut elements = Vec::with_capacity(inputs);
        for _ in 0..inputs {
            let len = next()? as usize;
            if len > 256 {
                return None;
            }
            let mut name = Vec::with_capacity(len.next_multiple_of(4));
            for _ in 0..len.div_ceil(4) {
                name.extend(next()?.to_le_bytes());
            }
            name.truncate(len);
            g.names.push(CString::new(name).ok()?);
            elements.push(D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR::null(),
                SemanticIndex: next()?,
                Format: DXGI_FORMAT(next()? as i32),
                InputSlot: next()?,
                AlignedByteOffset: next()?,
                InputSlotClass: D3D12_INPUT_CLASSIFICATION(next()? as i32),
                InstanceDataStepRate: next()?,
            });
        }
        // The names point into `names`, whose strings stay where they are.
        g.inputs = elements
            .into_iter()
            .zip(&g.names)
            .map(|(e, name)| D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(name.as_ptr().cast()),
                ..e
            })
            .collect();
        g.strip_cut = D3D12_INDEX_BUFFER_STRIP_CUT_VALUE(next()? as i32);
        g.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE(next()? as i32);
        for f in &mut g.targets.RTFormats {
            *f = DXGI_FORMAT(next()? as i32);
        }
        g.targets.NumRenderTargets = next()?;
        g.depth_format = DXGI_FORMAT(next()? as i32);
        g.samples = DXGI_SAMPLE_DESC {
            Count: next()?,
            Quality: next()?,
        };
        match next() {
            None => {}
            Some(1) => g.depth_bounds = true,
            Some(_) => return None,
        }
        (at == words.len()).then_some(g)
    }

    fn depth1(&self) -> D3D12_DEPTH_STENCIL_DESC1 {
        let d = &self.depth;
        D3D12_DEPTH_STENCIL_DESC1 {
            DepthEnable: d.DepthEnable,
            DepthWriteMask: d.DepthWriteMask,
            DepthFunc: d.DepthFunc,
            StencilEnable: d.StencilEnable,
            StencilReadMask: d.StencilReadMask,
            StencilWriteMask: d.StencilWriteMask,
            FrontFace: d.FrontFace,
            BackFace: d.BackFace,
            DepthBoundsTestEnable: self.depth_bounds.into(),
        }
    }

    /// The vertex buffer slots the input layout reads.
    fn slots(&self) -> u32 {
        self.inputs
            .iter()
            .fold(0, |m, e| m | 1 << e.InputSlot.min(31))
    }

    /// The input elements with their byte offsets worked out.
    fn elements(&self) -> Vec<Input> {
        let mut next = [0u32; 32];
        self.inputs
            .iter()
            .map(|e| {
                let slot = e.InputSlot.min(31) as usize;
                let format = e.Format.0 as u32;
                let offset = if e.AlignedByteOffset == D3D12_APPEND_ALIGNED_ELEMENT {
                    next[slot]
                } else {
                    e.AlignedByteOffset
                };
                let bytes = crate::resource::element(format).map_or(0, |(b, _)| b as u32);
                next[slot] = offset + bytes;
                Input {
                    slot: slot as u32,
                    offset,
                    format,
                    per_instance: e.InputSlotClass == D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA,
                }
            })
            .collect()
    }
}

/// The version of [`GraphicsState::encode`]'s words: a change to them
/// takes a new one, and records of the old are passed over.
const STATE_VERSION: u32 = 1;

/// One input element: vertex buffer slot, byte offset, format.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Input {
    pub(crate) slot: u32,
    pub(crate) offset: u32,
    pub(crate) format: u32,
    pub(crate) per_instance: bool,
}

/// The console's own primitive topology types.
const RECTANGLES: i32 = 19;
const QUADS: i32 = 32;

/// Whether the title's root SRVs are bound as one-view tables of the
/// buffer's host copy, whose reads past its end return zeros, rather than
/// as root descriptors, which have no size: a mesh shader's vertex fetch
/// has no record limit, and a read past the copy reaches whatever the host
/// placed after it (memory it has freed: the device is removed, upstream
/// PR #493). `VICTORY_ROOT_SRV_DIRECT=1` goes back to root descriptors.
pub(crate) fn bounded_root_srvs() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ROOT_SRV_DIRECT").is_none())
}

/// One stage of a host pipeline and where its bindings go.
pub(crate) struct Stage {
    pub(crate) shader: Arc<Shader>,
    /// The shader's translation this pipeline was made with (a diagnostics
    /// build can translate it again meanwhile, `crate::reload`).
    translated: Arc<Translated>,
    /// The root parameter of its user data, and its size in dwords.
    pub(crate) user_data: Option<(u32, u32)>,
    /// Root parameters of its root views: (title root parameter, ours).
    pub(crate) root_cbvs: Vec<(u8, u32)>,
    pub(crate) root_srvs: Vec<(u8, u32)>,
    /// Root UAVs: one-view tables like the SRVs (or root descriptors with
    /// `VICTORY_ROOT_SRV_DIRECT=1`).
    pub(crate) root_uavs: Vec<(u8, u32)>,
}

impl Stage {
    pub(crate) fn translated(&self) -> &Translated {
        &self.translated
    }
}

pub(crate) struct HostPipeline {
    /// A compute pipeline (else graphics).
    pub(crate) compute: bool,
    /// A mesh pipeline (graphics without vertex input).
    pub(crate) mesh: bool,
    pub(crate) pso: ID3D12PipelineState,
    pub(crate) root: ID3D12RootSignature,
    /// Vertex (or mesh), then pixel, then geometry stage, or the compute
    /// stage.
    pub(crate) stages: Vec<Stage>,
    /// The vertex buffer slots it reads (bit per slot).
    pub(crate) slots: u32,
    pub(crate) inputs: Vec<Input>,
    /// Has the geometry stage that completes the console's rectangles
    /// (`victory_shader::emit::rect_list_gs`): its rectangle draws go out
    /// as the title gives them, three vertices a rectangle.
    pub(crate) rects: bool,
    /// Its shaders, for reports of slow submissions.
    pub(crate) name: String,
    /// Its depth, stencil, cull and blend state in short, for the frame
    /// listing (empty for compute).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(crate) state: String,
}

/// Reasons [`refuse`] has logged.
static REFUSALS: std::sync::Mutex<Vec<&str>> = std::sync::Mutex::new(Vec::new());

/// Logs a pipeline that gets no host pipeline, once per reason.
/// The root dwords of one root parameter (D3D12: constants one each, a
/// table 1, a root descriptor 2).
fn param_dwords(p: &D3D12_ROOT_PARAMETER1) -> u32 {
    match p.ParameterType {
        // SAFETY: the union member the type names.
        D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS => unsafe {
            p.Anonymous.Constants.Num32BitValues
        },
        D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE => 1,
        _ => 2,
    }
}

fn refuse(reason: &'static str, shaders: &[Arc<Shader>]) -> Option<HostPipeline> {
    let mut seen = REFUSALS.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&reason) {
        seen.push(reason);
        tracing::warn!(?shaders, "no host pipeline: {reason} (logged once)");
    }
    None
}

/// Lets [`refuse`] log each reason once more (diagnostics, after the
/// translator is reloaded).
#[cfg(feature = "diagnostics")]
pub(crate) fn forget_refusals() {
    REFUSALS.lock().unwrap_or_else(|e| e.into_inner()).clear();
}

impl HostPipeline {
    /// A host pipeline for vertex (or mesh), geometry and pixel shaders
    /// with the graphics state `g`, or for one compute shader. A title's
    /// geometry shader is the console's merged geometry stage (upstream PR
    /// #1924).
    pub(crate) fn new(shaders: &[Arc<Shader>], g: Option<&GraphicsState>) -> Option<HostPipeline> {
        // For the report when the host device is removed: what this thread
        // has in the library from here on.
        super::library::label(format!("{shaders:?}"));
        let find = |stage| shaders.iter().find(|s| s.stage == stage);
        let compute = match shaders {
            [cs] if cs.stage == "compute" => Some(cs),
            _ => None,
        };
        if compute.is_none()
            && shaders
                .iter()
                .any(|s| !matches!(s.stage, "vertex" | "geometry" | "pixel" | "mesh"))
        {
            return refuse(
                "only vertex, geometry, mesh, pixel and compute stages are translated",
                shaders,
            );
        }
        let mesh = find("mesh");
        let geometry = find("geometry").filter(|_| compute.is_none());
        if geometry.is_some() && mesh.is_some() {
            return refuse("a geometry shader in a mesh pipeline", shaders);
        }
        // Rectangle lists are completed by a geometry shader of the host's
        // own (below): the host has one geometry stage, and the two are not
        // chained.
        if geometry.is_some() && g.is_some_and(|g| g.topology.0 == RECTANGLES) {
            return refuse(
                "a geometry shader drawing rectangle lists (both need the host's geometry stage)",
                shaders,
            );
        }
        let stages = if let Some(cs) = compute {
            vec![(cs, D3D12_SHADER_VISIBILITY_ALL)]
        } else {
            let first = match (mesh, find("vertex")) {
                (Some(ms), _) => (ms, D3D12_SHADER_VISIBILITY_MESH),
                (None, Some(vs)) => (vs, D3D12_SHADER_VISIBILITY_VERTEX),
                (None, None) => return refuse("no vertex or mesh shader", shaders),
            };
            let mut stages = vec![first];
            stages.extend(find("pixel").map(|ps| (ps, D3D12_SHADER_VISIBILITY_PIXEL)));
            stages.extend(geometry.map(|gs| (gs, D3D12_SHADER_VISIBILITY_GEOMETRY)));
            stages
        };
        if mesh.is_some() && !host()?.mesh_shaders() {
            return refuse(
                "the host GPU has no mesh shaders (or no shader model 6.6)",
                shaders,
            );
        }
        // Each translation read once: all of the pipeline is made from the
        // same one, even if a diagnostics build translates again meanwhile.
        let translations = stages
            .iter()
            .map(|(s, _)| s.translated().cloned())
            .collect::<Option<Vec<Arc<Translated>>>>()?;
        // The translation of the stage named `stage`, if there is one.
        let translation = |stage: &str| {
            (stages.iter().position(|(s, _)| s.stage == stage)).map(|i| &translations[i])
        };
        let host = host()?;

        // The root signature the translated shaders' bindings define.
        let mut params: Vec<D3D12_ROOT_PARAMETER1> = Vec::new();
        // The ranges table parameters point at, alive until the root
        // signature is made.
        let mut ranges: Vec<Box<D3D12_DESCRIPTOR_RANGE1>> = Vec::new();
        let mut samplers = Vec::new();
        let mut bound = Vec::new();
        for (&(shader, visibility), translated) in stages.iter().zip(&translations) {
            let t = &translated.host;
            let mut stage = Stage {
                shader: shader.clone(),
                translated: translated.clone(),
                user_data: None,
                root_cbvs: Vec::new(),
                root_srvs: Vec::new(),
                root_uavs: Vec::new(),
            };
            let dwords = t.user_data_dwords();
            if dwords > 0 {
                stage.user_data = Some((params.len() as u32, dwords));
                params.push(D3D12_ROOT_PARAMETER1 {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        Constants: D3D12_ROOT_CONSTANTS {
                            ShaderRegister: 0,
                            RegisterSpace: USER_DATA_SPACE,
                            Num32BitValues: dwords,
                        },
                    },
                    ShaderVisibility: visibility,
                });
            }
            for (slots, kind, out) in [
                (
                    &t.root_cbvs,
                    D3D12_ROOT_PARAMETER_TYPE_CBV,
                    &mut stage.root_cbvs,
                ),
                (
                    &t.root_srvs,
                    D3D12_ROOT_PARAMETER_TYPE_SRV,
                    &mut stage.root_srvs,
                ),
                (
                    &t.root_uavs,
                    D3D12_ROOT_PARAMETER_TYPE_UAV,
                    &mut stage.root_uavs,
                ),
            ] {
                for &slot in slots {
                    let uav = kind == D3D12_ROOT_PARAMETER_TYPE_UAV;
                    // Ours, not the title's, stay root descriptors: the
                    // table of strides, the directory of title memory by
                    // address and its fault notes.
                    // (`HostShader::root_dwords` counts by the same rule.)
                    let ours = if uav {
                        victory_shader::emit::host_owned_uav(slot)
                    } else {
                        victory_shader::emit::host_owned_srv(slot)
                    };
                    if (uav || kind == D3D12_ROOT_PARAMETER_TYPE_SRV)
                        && !ours
                        && bounded_root_srvs()
                    {
                        // A one-view table: the view's size bounds the
                        // reads (and a root UAV's writes), which a root
                        // descriptor leaves unbounded.
                        // (Our own table of strides stays a descriptor.)
                        ranges.push(Box::new(D3D12_DESCRIPTOR_RANGE1 {
                            RangeType: if uav {
                                D3D12_DESCRIPTOR_RANGE_TYPE_UAV
                            } else {
                                D3D12_DESCRIPTOR_RANGE_TYPE_SRV
                            },
                            NumDescriptors: 1,
                            BaseShaderRegister: u32::from(slot),
                            RegisterSpace: ROOT_CBV_SPACE,
                            Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE
                                | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE,
                            OffsetInDescriptorsFromTableStart: 0,
                        }));
                        let range: *const D3D12_DESCRIPTOR_RANGE1 = &**ranges.last()?;
                        out.push((slot, params.len() as u32));
                        params.push(D3D12_ROOT_PARAMETER1 {
                            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                                    NumDescriptorRanges: 1,
                                    pDescriptorRanges: range,
                                },
                            },
                            ShaderVisibility: visibility,
                        });
                        continue;
                    }
                    out.push((slot, params.len() as u32));
                    params.push(D3D12_ROOT_PARAMETER1 {
                        ParameterType: kind,
                        Anonymous: D3D12_ROOT_PARAMETER1_0 {
                            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                                ShaderRegister: u32::from(slot),
                                RegisterSpace: ROOT_CBV_SPACE,
                                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                            },
                        },
                        ShaderVisibility: visibility,
                    });
                }
            }
            for (n, s) in t.static_samplers.iter().enumerate() {
                samplers.push(D3D12_STATIC_SAMPLER_DESC {
                    Filter: D3D12_FILTER(s.filter as i32),
                    AddressU: D3D12_TEXTURE_ADDRESS_MODE(s.address[0] as i32),
                    AddressV: D3D12_TEXTURE_ADDRESS_MODE(s.address[1] as i32),
                    AddressW: D3D12_TEXTURE_ADDRESS_MODE(s.address[2] as i32),
                    MipLODBias: s.mip_lod_bias,
                    MaxAnisotropy: s.max_anisotropy,
                    ComparisonFunc: D3D12_COMPARISON_FUNC(s.comparison as i32),
                    BorderColor: D3D12_STATIC_BORDER_COLOR(s.border as i32),
                    MinLOD: s.min_lod,
                    MaxLOD: s.max_lod,
                    ShaderRegister: n as u32,
                    RegisterSpace: SAMPLER_SPACE,
                    ShaderVisibility: visibility,
                });
            }
            bound.push(stage);
        }
        // The root dwords: as the translations count them (the warm's
        // `--check-roots` and the translator's budget go by that count), and
        // past D3D12's limit a pipeline that cannot be made, said as such.
        let dwords: u32 = params.iter().map(param_dwords).sum();
        let counted: u32 = translations
            .iter()
            .map(|t| t.host.root_dwords(bounded_root_srvs()))
            .sum();
        if dwords != counted {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(
                    dwords,
                    counted,
                    ?shaders,
                    "a host root signature's dwords differ from its translations' count (HostShader::root_dwords is out of date; logged once)"
                );
            });
        }
        if dwords > victory_shader::emit::ROOT_SIGNATURE_DWORDS {
            tracing::warn!(
                dwords,
                ?shaders,
                "no host pipeline: its stages' root parameters pass D3D12's 64 dwords"
            );
            return None;
        }
        // Its static samplers have their places in the driver's table first
        // (`sampler_order`, fxceless 9e907466c): the same in every run.
        super::sampler_order::before(&host.device, &samplers);
        let (root, root_blob) =
            match root_signature(&host.device, &params, &samplers, compute.is_some()) {
                Ok(root) => root,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host root signature refused");
                    return None;
                }
            };
        // Stage 0 is the first; the pixel (1) and geometry (2) stages by
        // name (either may be missing).
        let code = |i: usize| {
            let t = match i {
                0 => translations.first(),
                1 => translation("pixel"),
                _ => translation("geometry"),
            };
            t.map_or(D3D12_SHADER_BYTECODE::default(), |t| {
                D3D12_SHADER_BYTECODE {
                    pShaderBytecode: t.host.dxil.as_ptr().cast(),
                    BytecodeLength: t.host.dxil.len(),
                }
            })
        };
        if compute.is_some() {
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                // SAFETY: a borrowed pointer the description never releases.
                pRootSignature: unsafe { std::mem::transmute_copy(&root) },
                CS: code(0),
                ..Default::default()
            };
            let name = super::library::name("compute", &root_blob, &[&code_bytes(&code(0))], "");
            let made = super::library::pipeline(
                &name,
                // SAFETY: the description points at live data.
                |library, name| unsafe { library.LoadComputePipeline(name, &desc) },
                // SAFETY: as above.
                || unsafe { host.device.CreateComputePipelineState(&desc) },
            );
            let pso = match made {
                Ok(pso) => pso,
                Err(_) if super::library::skipped() => return None,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host pipeline refused");
                    host.log_messages();
                    return None;
                }
            };
            tracing::info!(?shaders, "host pipeline");
            crate::host::name(&pso, || format!("{shaders:?}"));
            return Some(HostPipeline {
                compute: true,
                mesh: false,
                pso,
                root,
                stages: bound,
                name: format!("{shaders:?}"),
                slots: 0,
                inputs: Vec::new(),
                rects: false,
                state: String::new(),
            });
        }
        let Some(g) = g else {
            return refuse("graphics state not kept (plain description)", shaders);
        };
        let depth_bounds = if g.depth_bounds {
            if host.depth_bounds() {
                true
            } else {
                static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                    tracing::warn!(
                        "a pipeline enables the depth bounds test, which the host GPU does not support: its draws pass at every depth"
                    );
                }
                false
            }
        } else {
            false
        };
        let state = g.describe();
        if mesh.is_some() {
            // "triangles": the stream names its topology since it did not
            // load from the library without one (see `mesh_pipeline`); a
            // new name keeps such entries, stored before, from being
            // looked up again.
            let name = super::library::name(
                "mesh triangles",
                &root_blob,
                &[&code_bytes(&code(0)), &code_bytes(&code(1))],
                &state,
            );
            let pso = match mesh_pipeline(
                &host.device,
                &root,
                code(0),
                code(1),
                g,
                depth_bounds,
                &name,
            ) {
                Ok(pso) => pso,
                Err(_) if super::library::skipped() => return None,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host mesh pipeline refused");
                    host.log_messages();
                    return None;
                }
            };
            tracing::info!(?shaders, "host mesh pipeline");
            crate::host::name(&pso, || format!("{shaders:?}"));
            return Some(HostPipeline {
                compute: false,
                mesh: true,
                pso,
                root,
                stages: bound,
                name: format!("{shaders:?}"),
                slots: 0,
                inputs: Vec::new(),
                rects: false,
                state: String::new(),
            });
        }

        // A pipeline the title makes for rectangles gets a geometry stage
        // that completes each one from the three vertices the vertex
        // shader made. Without it (refused here or by the host) the draws
        // fall back on what `draw` does for rectangles.
        let mut rect_gs = None;
        if g.topology.0 == RECTANGLES {
            let ps = translation("pixel");
            let vs = &translations[0].host.dxil;
            match victory_shader::emit::rect_list_gs(vs, ps.map(|t| &t.host.dxil[..])) {
                Ok(gs) => rect_gs = Some(gs),
                Err(e) => tracing::warn!(error = %e, ?shaders, "no rectangle geometry stage"),
            }
        }
        let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            // SAFETY: a borrowed pointer the description never releases.
            pRootSignature: unsafe { std::mem::transmute_copy(&root) },
            VS: code(0),
            PS: code(1),
            // A title's geometry shader, else the rectangle stage (never
            // both, see above).
            GS: match &rect_gs {
                _ if geometry.is_some() => code(2),
                Some(gs) => D3D12_SHADER_BYTECODE {
                    pShaderBytecode: gs.as_ptr().cast(),
                    BytecodeLength: gs.len(),
                },
                None => D3D12_SHADER_BYTECODE::default(),
            },
            BlendState: g.host_blend(),
            SampleMask: g.sample_mask,
            RasterizerState: g.rasterizer,
            DepthStencilState: g.depth,
            InputLayout: D3D12_INPUT_LAYOUT_DESC {
                pInputElementDescs: g.inputs.as_ptr(),
                NumElements: g.inputs.len() as u32,
            },
            IBStripCutValue: g.strip_cut,
            // The console's rectangle and quad types draw as triangles on
            // the host (see `draw`).
            PrimitiveTopologyType: match g.topology.0 {
                RECTANGLES | QUADS => D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                _ => g.topology,
            },
            NumRenderTargets: g.targets.NumRenderTargets,
            RTVFormats: g.targets.RTFormats,
            DSVFormat: g.depth_format,
            SampleDesc: g.samples,
            ..Default::default()
        };
        // A pipeline with the geometry stage has a name of its own in the
        // library; the others keep theirs.
        let name = |gs: Option<&Vec<u8>>| match gs {
            _ if geometry.is_some() => super::library::name(
                "graphics geometry",
                &root_blob,
                &[
                    &code_bytes(&code(0)),
                    &code_bytes(&code(1)),
                    &code_bytes(&code(2)),
                ],
                &state,
            ),
            Some(gs) => super::library::name(
                "graphics rectangles",
                &root_blob,
                &[&code_bytes(&code(0)), &code_bytes(&code(1)), &gs[..]],
                &state,
            ),
            None => super::library::name(
                "graphics",
                &root_blob,
                &[&code_bytes(&code(0)), &code_bytes(&code(1))],
                &state,
            ),
        };
        let make = |desc: &D3D12_GRAPHICS_PIPELINE_STATE_DESC, name: &str| {
            if depth_bounds {
                return graphics_depth_bounds_pipeline(&host.device, &root, desc, g.depth1(), name);
            }
            super::library::pipeline(
                name,
                // SAFETY: the description points at live data.
                |library, name| unsafe { library.LoadGraphicsPipeline(name, desc) },
                // SAFETY: as above.
                || unsafe { host.device.CreateGraphicsPipelineState(desc) },
            )
        };
        let mut made = make(&desc, &name(rect_gs.as_ref()));
        if made.is_err() && rect_gs.is_some() && !super::library::skipped() {
            // The host refused the geometry stage: once more without it.
            tracing::warn!(
                ?shaders,
                "host pipeline refused with the rectangle geometry stage"
            );
            host.log_messages();
            desc.GS = D3D12_SHADER_BYTECODE::default();
            rect_gs = None;
            made = make(&desc, &name(None));
        }
        let pso = match made {
            Ok(pso) => pso,
            Err(_) if super::library::skipped() => return None,
            Err(e) => {
                tracing::warn!(error = %e, ?shaders, "host pipeline refused");
                host.log_messages();
                return None;
            }
        };
        tracing::info!(?shaders, "host pipeline");
        crate::host::name(&pso, || format!("{shaders:?}"));
        tracing::debug!(
            ?shaders,
            depth = ?g.depth,
            depth_bounds,
            dsv = g.depth_format.0,
            targets = ?&g.targets.RTFormats[..g.targets.NumRenderTargets.min(8) as usize],
            blend = ?g.blend.RenderTarget[0],
            cull = g.rasterizer.CullMode.0,
            "host graphics state"
        );
        Some(HostPipeline {
            compute: false,
            mesh: false,
            pso,
            root,
            stages: bound,
            name: format!("{shaders:?}"),
            slots: g.slots(),
            inputs: g.elements(),
            rects: rect_gs.is_some(),
            state: {
                let (d, r, b) = (&g.depth, &g.rasterizer, &g.blend.RenderTarget[0]);
                let face = |f: &D3D12_DEPTH_STENCILOP_DESC| {
                    format!(
                        "fail {} depth-fail {} pass {} func {}",
                        f.StencilFailOp.0,
                        f.StencilDepthFailOp.0,
                        f.StencilPassOp.0,
                        f.StencilFunc.0
                    )
                };
                let bounds = if depth_bounds { " bounds true" } else { "" };
                format!(
                    "depth {} write {} func {}{bounds}; stencil {} read {:#x} write {:#x} front [{}] back [{}]; cull {} front-ccw {}; blend {} src {} dst {} op {} mask {:#x}",
                    d.DepthEnable.as_bool(),
                    d.DepthWriteMask.0,
                    d.DepthFunc.0,
                    d.StencilEnable.as_bool(),
                    d.StencilReadMask,
                    d.StencilWriteMask,
                    face(&d.FrontFace),
                    face(&d.BackFace),
                    r.CullMode.0,
                    r.FrontCounterClockwise.as_bool(),
                    b.BlendEnable.as_bool(),
                    b.SrcBlend.0,
                    b.DestBlend.0,
                    b.BlendOp.0,
                    b.RenderTargetWriteMask
                )
            },
        })
    }
}

/// A stream subobject: its type, then its description, pointer-aligned.
#[repr(C, align(8))]
struct Sub<T>(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, T);

fn stream_pipeline<S>(
    device: &ID3D12Device,
    stream: &mut S,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
        SizeInBytes: size_of::<S>(),
        pPipelineStateSubobjectStream: std::ptr::from_mut(stream).cast(),
    };
    let device = device.cast::<ID3D12Device2>()?;
    super::library::pipeline(
        name,
        // SAFETY: the stream holds whole subobjects pointing at live data.
        |library, name| unsafe { library.LoadPipeline(name, &desc) },
        // SAFETY: as above.
        || unsafe { device.CreatePipelineState(&desc) },
    )
}

/// A graphics pipeline enabling the depth bounds test: `D3D12_GRAPHICS_PIPELINE_STATE_DESC`
/// has no field for `DepthBoundsTestEnable`, so it is created and loaded as a
/// pipeline-state stream with `DEPTH_STENCIL1`.
fn graphics_depth_bounds_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    depth: D3D12_DEPTH_STENCIL_DESC1,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    #[repr(C)]
    struct Stream {
        root: Sub<*mut std::ffi::c_void>,
        vs: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D3D12_DEPTH_STENCIL_DESC1>,
        input: Sub<D3D12_INPUT_LAYOUT_DESC>,
        strip_cut: Sub<D3D12_INDEX_BUFFER_STRIP_CUT_VALUE>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
    }
    #[repr(C)]
    struct StreamGs {
        base: Stream,
        gs: Sub<D3D12_SHADER_BYTECODE>,
    }
    let targets = D3D12_RT_FORMAT_ARRAY {
        RTFormats: d.RTVFormats,
        NumRenderTargets: d.NumRenderTargets,
    };
    let base = Stream {
        root: Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
            root.as_raw(),
        ),
        vs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, d.VS),
        ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, d.PS),
        blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, d.BlendState),
        mask: Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK,
            d.SampleMask,
        ),
        raster: Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER,
            d.RasterizerState,
        ),
        depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, depth),
        input: Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT,
            d.InputLayout,
        ),
        strip_cut: Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE,
            d.IBStripCutValue,
        ),
        topology: Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
            d.PrimitiveTopologyType,
        ),
        targets: Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
            targets,
        ),
        dsv: Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT,
            d.DSVFormat,
        ),
        samples: Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC,
            d.SampleDesc,
        ),
    };
    if d.GS.pShaderBytecode.is_null() {
        let mut stream = base;
        stream_pipeline(device, &mut stream, name)
    } else {
        let mut stream = StreamGs {
            base,
            gs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS, d.GS),
        };
        stream_pipeline(device, &mut stream, name)
    }
}

/// A mesh pipeline from the title's graphics state: the pipeline-state
/// stream form (no input layout).
///
/// The stream names a triangle topology, which D3D12 does not need for a
/// mesh shader: without it the pipeline library refuses to load a stored
/// pipeline with the very stream it was made from (`E_INVALIDARG`; debug
/// layer message 972, "does not match the one used to create the PSO"), so
/// every mesh pipeline was compiled again, and its store then refused (970,
/// "already exists"). The translation makes triangle mesh shaders only
/// (`mesh_prologue` refuses others), and the debug layer wants the two to
/// agree (1323).
fn mesh_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    ms: D3D12_SHADER_BYTECODE,
    ps: D3D12_SHADER_BYTECODE,
    g: &GraphicsState,
    depth_bounds: bool,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    #[repr(C)]
    struct Stream<D> {
        root: Sub<*mut std::ffi::c_void>,
        ms: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
    }
    let build = |depth: Sub<_>| {
        let mut stream = Stream {
            root: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
                root.as_raw(),
            ),
            ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms),
            ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps),
            blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, g.host_blend()),
            mask: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK,
                g.sample_mask,
            ),
            raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, g.rasterizer),
            depth,
            targets: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
                g.targets,
            ),
            dsv: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT,
                g.depth_format,
            ),
            samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples),
            topology: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            ),
        };
        stream_pipeline(device, &mut stream, name)
    };
    if depth_bounds {
        let mut stream = Stream {
            root: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
                root.as_raw(),
            ),
            ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms),
            ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps),
            blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, g.host_blend()),
            mask: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK,
                g.sample_mask,
            ),
            raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, g.rasterizer),
            depth: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1,
                g.depth1(),
            ),
            targets: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
                g.targets,
            ),
            dsv: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT,
                g.depth_format,
            ),
            samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples),
            topology: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            ),
        };
        stream_pipeline(device, &mut stream, name)
    } else {
        build(Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL,
            g.depth,
        ))
    }
}

/// The bytes of shader code (none for an absent stage).
fn code_bytes(code: &D3D12_SHADER_BYTECODE) -> Vec<u8> {
    if code.pShaderBytecode.is_null() {
        return Vec::new();
    }
    // SAFETY: a translation's own bytes, alive while its shader is.
    unsafe { std::slice::from_raw_parts(code.pShaderBytecode.cast::<u8>(), code.BytecodeLength) }
        .to_vec()
}

fn root_signature(
    device: &ID3D12Device,
    params: &[D3D12_ROOT_PARAMETER1],
    samplers: &[D3D12_STATIC_SAMPLER_DESC],
    compute: bool,
) -> windows::core::Result<(ID3D12RootSignature, Vec<u8>)> {
    let input = if compute {
        D3D12_ROOT_SIGNATURE_FLAG_NONE
    } else {
        D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT
    };
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: windows::Win32::Graphics::Direct3D12::D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: samplers.len() as u32,
                pStaticSamplers: samplers.as_ptr(),
                Flags: input
                    | D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                    | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
            },
        },
    };
    // SAFETY: the description points at live arrays; the blob is read in
    // full before it is released.
    unsafe {
        let mut blob: Option<ID3DBlob> = None;
        let mut error: Option<ID3DBlob> = None;
        if let Err(e) = D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut error)) {
            if let Some(error) = error {
                let text = std::slice::from_raw_parts(
                    error.GetBufferPointer().cast::<u8>(),
                    error.GetBufferSize(),
                );
                tracing::warn!("root signature: {}", String::from_utf8_lossy(text));
            }
            return Err(e);
        }
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        Ok((device.CreateRootSignature(0, bytes)?, bytes.to_vec()))
    }
}

/// Whether a target format holds integers (`_UINT` or `_SINT`), which the
/// host cannot blend.
fn integer_format(f: DXGI_FORMAT) -> bool {
    matches!(
        f.0,
        3 | 4
            | 7
            | 8
            | 12
            | 14
            | 17
            | 18
            | 25
            | 30
            | 32
            | 36
            | 38
            | 42
            | 43
            | 50
            | 52
            | 57
            | 59
            | 62
            | 64
    )
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::sync::atomic::Ordering;

    use super::*;

    /// A triangle mesh shader of our own and a pixel shader for it.
    const MS: &str = "struct V { float4 p : SV_Position; };
        [outputtopology(\"triangle\")] [numthreads(1, 1, 1)]
        void main(out vertices V v[3], out indices uint3 t[1]) {
            SetMeshOutputCounts(3, 1);
            v[0].p = float4(0, 0, 0, 1);
            v[1].p = float4(1, 0, 0, 1);
            v[2].p = float4(0, 1, 0, 1);
            t[0] = uint3(0, 1, 2);
        }";
    const PS: &str = "float4 main() : SV_Target { return 1; }";

    /// The PC `dxc.exe` (`VICTORY_PC_DXC`, else the newest Windows SDK's).
    fn dxc() -> Option<PathBuf> {
        let dxc = match std::env::var_os("VICTORY_PC_DXC") {
            Some(p) => PathBuf::from(p),
            None => victory_shader::emit::validator::Validator::default_path()?
                .with_file_name("dxc.exe"),
        };
        dxc.exists().then_some(dxc)
    }

    fn compile(dxc: &Path, dir: &Path, src: &str, profile: &str) -> Vec<u8> {
        let (hlsl, out) = (
            dir.join(format!("{profile}.hlsl")),
            dir.join(format!("{profile}.dxil")),
        );
        std::fs::write(&hlsl, src).unwrap();
        let status = std::process::Command::new(dxc)
            .args(["-nologo", "-T", profile, "-E", "main", "-Fo"])
            .arg(&out)
            .arg(&hlsl)
            .status()
            .unwrap();
        assert!(status.success(), "dxc failed for {profile}");
        std::fs::read(out).unwrap()
    }

    fn code(bytes: &[u8]) -> D3D12_SHADER_BYTECODE {
        D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        }
    }

    /// A recorded state comes back as the same state: the same description
    /// (so the same library name and early key), and damage is refused.
    #[test]
    fn graphics_states_round_trip_through_their_words() {
        let mut g = GraphicsState::default();
        let empty = GraphicsState::decode(&g.encode()).expect("the default state");
        assert_eq!(empty.describe(), g.describe());

        g.blend.IndependentBlendEnable = true.into();
        g.blend.RenderTarget[3].BlendEnable = true.into();
        g.blend.RenderTarget[3].SrcBlend = D3D12_BLEND_SRC_ALPHA;
        g.blend.RenderTarget[3].RenderTargetWriteMask = 0x7;
        g.sample_mask = 0xf;
        g.rasterizer.CullMode = D3D12_CULL_MODE_NONE;
        g.rasterizer.DepthBias = -3;
        g.rasterizer.SlopeScaledDepthBias = 1.5;
        g.depth.StencilEnable = true.into();
        g.depth.StencilReadMask = 0x3c;
        g.depth.BackFace.StencilPassOp = D3D12_STENCIL_OP_INCR;
        g.names = vec![
            CString::new("POSITION").unwrap(),
            CString::new("TEXCOORD").unwrap(),
        ];
        g.inputs = g
            .names
            .iter()
            .enumerate()
            .map(|(i, name)| D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(name.as_ptr().cast()),
                SemanticIndex: i as u32,
                Format: DXGI_FORMAT_R32G32B32_FLOAT,
                InputSlot: i as u32,
                AlignedByteOffset: D3D12_APPEND_ALIGNED_ELEMENT,
                InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                InstanceDataStepRate: 0,
            })
            .collect();
        g.strip_cut = D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFFFFFF;
        g.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE(RECTANGLES);
        g.targets.NumRenderTargets = 2;
        g.targets.RTFormats[0] = DXGI_FORMAT_R16G16B16A16_FLOAT;
        g.targets.RTFormats[1] = DXGI_FORMAT_R10G10B10A2_UNORM;
        g.depth_format = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
        g.samples.Count = 4;

        let words = g.encode();
        let back = GraphicsState::decode(&words).expect("decoded");
        assert_eq!(back.describe(), g.describe());
        assert_eq!(back.encode(), words);
        // The names the elements point at are the decoded state's own.
        // SAFETY: a name of `back`, alive here.
        let first = unsafe { CStr::from_ptr(back.inputs[1].SemanticName.0.cast()) };
        assert_eq!(first.to_str().unwrap(), "TEXCOORD");
        assert_eq!(back.slots(), 0b11);

        assert!(GraphicsState::decode(&words[..words.len() - 1]).is_none());
        assert!(GraphicsState::decode(&[words.as_slice(), &[0]].concat()).is_none());
        let mut other = words.clone();
        other[0] = STATE_VERSION + 1;
        assert!(GraphicsState::decode(&other).is_none());
    }

    /// Blending stays on float and unorm targets and goes off on integer
    /// ones; with one blend for every target, each target gets its own.
    #[test]
    fn integer_targets_are_not_blended() {
        let mut g = GraphicsState::default();
        g.targets.NumRenderTargets = 3;
        g.targets.RTFormats[0] = DXGI_FORMAT_R32_FLOAT;
        g.targets.RTFormats[1] = DXGI_FORMAT_R8G8B8A8_UNORM;
        g.targets.RTFormats[2] = DXGI_FORMAT_R8_UINT;
        g.blend.RenderTarget[0].BlendEnable = true.into();
        g.blend.RenderTarget[0].BlendOp = D3D12_BLEND_OP_MAX;
        let b = g.host_blend();
        assert!(b.IndependentBlendEnable.as_bool());
        let on: Vec<bool> = (0..3)
            .map(|i| b.RenderTarget[i].BlendEnable.as_bool())
            .collect();
        assert_eq!(on, [true, true, false]);
        assert_eq!(b.RenderTarget[1].BlendOp, D3D12_BLEND_OP_MAX);

        g.blend.IndependentBlendEnable = true.into();
        g.blend.RenderTarget[2] = g.blend.RenderTarget[0];
        let b = g.host_blend();
        assert!(b.RenderTarget[0].BlendEnable.as_bool());
        assert!(!b.RenderTarget[1].BlendEnable.as_bool());
        assert!(!b.RenderTarget[2].BlendEnable.as_bool());

        // Nothing to change: the description as the title gave it.
        g.targets.RTFormats[2] = DXGI_FORMAT_R8_UNORM;
        assert_eq!(g.host_blend(), g.blend);
    }

    /// A mesh pipeline whose integer target the title blends (the
    /// windshield wiper mask's R8_UINT target with MAX) is made.
    #[test]
    fn gpu_a_mesh_pipeline_blending_an_integer_target_is_made() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        if !host.mesh_shaders() {
            eprintln!("no host mesh shader support; skipped");
            return;
        }
        let Some(dxc) = dxc() else {
            eprintln!("no PC dxc.exe; skipped");
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let ms = compile(&dxc, dir.path(), MS, "ms_6_5");
        let ps = compile(
            &dxc,
            dir.path(),
            "uint main() : SV_Target { return 1; }",
            "ps_6_5",
        );
        let (root, root_blob) = root_signature(&host.device, &[], &[], false).unwrap();
        let mut g = GraphicsState::default();
        g.depth.DepthEnable = false.into();
        g.targets.NumRenderTargets = 1;
        g.targets.RTFormats[0] = DXGI_FORMAT_R8_UINT;
        g.blend.RenderTarget[0].BlendEnable = true.into();
        g.blend.RenderTarget[0].BlendOp = D3D12_BLEND_OP_MAX;
        let name = super::super::library::name(
            "mesh integer blend test",
            &root_blob,
            &[&ms, &ps],
            &g.describe(),
        );
        mesh_pipeline(&host.device, &root, code(&ms), code(&ps), &g, false, &name).expect("made");
    }

    /// A mesh pipeline made once is loaded from the library the next time,
    /// not compiled again (a stream without a topology never loads).
    /// Blending goes off for integer targets only, and a state without
    /// one that blends is left bit for bit.
    #[test]
    fn integer_targets_do_not_blend() {
        let mut g = GraphicsState::default();
        g.targets.NumRenderTargets = 3;
        g.targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        g.targets.RTFormats[1] = DXGI_FORMAT_R16G16B16A16_FLOAT;
        g.targets.RTFormats[2] = DXGI_FORMAT_R8_UINT;
        // No blending anywhere: untouched.
        let before = format!("{:?}", g.blend);
        assert!(!g.integer_targets_do_not_blend());
        assert_eq!(format!("{:?}", g.blend), before);
        // One state for all targets, blending on: each target its own
        // state, off for the integer one alone.
        g.blend.IndependentBlendEnable = false.into();
        g.blend.RenderTarget[0].BlendEnable = true.into();
        g.blend.RenderTarget[0].SrcBlend = D3D12_BLEND_SRC_ALPHA;
        assert!(g.integer_targets_do_not_blend());
        assert!(g.blend.IndependentBlendEnable.as_bool());
        assert!(g.blend.RenderTarget[0].BlendEnable.as_bool());
        assert!(g.blend.RenderTarget[1].BlendEnable.as_bool());
        assert_eq!(g.blend.RenderTarget[1].SrcBlend, D3D12_BLEND_SRC_ALPHA);
        assert!(!g.blend.RenderTarget[2].BlendEnable.as_bool());
        // Done once: nothing more to change.
        assert!(!g.integer_targets_do_not_blend());
        // Independent states, the integer target's own blending on.
        let mut g = GraphicsState::default();
        g.targets.NumRenderTargets = 2;
        g.targets.RTFormats[0] = DXGI_FORMAT_R32_UINT;
        g.targets.RTFormats[1] = DXGI_FORMAT_R8G8B8A8_UNORM;
        g.blend.IndependentBlendEnable = true.into();
        g.blend.RenderTarget[0].BlendEnable = true.into();
        g.blend.RenderTarget[1].BlendEnable = true.into();
        assert!(g.integer_targets_do_not_blend());
        assert!(!g.blend.RenderTarget[0].BlendEnable.as_bool());
        assert!(g.blend.RenderTarget[1].BlendEnable.as_bool());
        // A target past the count is not looked at.
        let mut g = GraphicsState::default();
        g.targets.NumRenderTargets = 1;
        g.targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        g.targets.RTFormats[1] = DXGI_FORMAT_R8_UINT;
        g.blend.RenderTarget[0].BlendEnable = true.into();
        assert!(!g.integer_targets_do_not_blend());
    }

    /// A draw needs another host pipeline only for a bound view whose
    /// format its pipeline does not name for that slot.
    #[test]
    fn bound_formats_are_compared_slot_by_slot() {
        let mut g = GraphicsState::default();
        g.targets.NumRenderTargets = 2;
        g.targets.RTFormats[0] = DXGI_FORMAT_R10G10B10A2_UNORM;
        g.targets.RTFormats[1] = DXGI_FORMAT_R8G8B8A8_UNORM;
        // Past the count: not declared.
        g.targets.RTFormats[2] = DXGI_FORMAT_R8_UINT;
        g.depth_format = DXGI_FORMAT_D32_FLOAT;
        let declared = g.formats();
        assert_eq!(declared, [24, 28, 0, 0, 0, 0, 0, 0, 40]);
        assert!(!formats_differ(&declared, &declared));
        // Fewer views bound than declared, or none: the draw goes as it is.
        assert!(!formats_differ(&declared, &[24, 0, 0, 0, 0, 0, 0, 0, 40]));
        assert!(!formats_differ(&declared, &[24, 28, 0, 0, 0, 0, 0, 0, 0]));
        assert!(!formats_differ(&declared, &[0; 9]));
        // Run 289: R11G11B10_FLOAT bound where R10G10B10A2_UNORM is declared.
        assert!(formats_differ(&declared, &[26, 28, 0, 0, 0, 0, 0, 0, 40]));
        // NOT a reason for another pipeline: a view in a slot the pipeline
        // declares nothing for; another depth format; a depth view where
        // none is declared.
        assert!(!formats_differ(&declared, &[24, 28, 28, 0, 0, 0, 0, 0, 40]));
        assert!(!formats_differ(&declared, &[24, 28, 0, 0, 0, 0, 0, 0, 45]));
        assert!(!formats_differ(
            &[24, 0, 0, 0, 0, 0, 0, 0, 0],
            &[24, 0, 0, 0, 0, 0, 0, 0, 40]
        ));
        // The formats of the pipeline for the bound views: the declared
        // slots take the bound formats, nothing else moves.
        assert_eq!(
            formats_for(&declared, &[26, 28, 28, 0, 0, 0, 0, 0, 45]),
            [26, 28, 0, 0, 0, 0, 0, 0, 40]
        );
        assert_eq!(
            formats_for(&declared, &[26, 0, 0, 0, 0, 0, 0, 0, 0]),
            [26, 28, 0, 0, 0, 0, 0, 0, 40]
        );
        assert_eq!(formats_for(&declared, &declared), declared);
    }

    /// The state for other bound formats: those formats, a name of its own
    /// in the library, everything else the title's, and blending decided
    /// again from the title's own blend state.
    #[test]
    fn a_state_for_the_bound_formats() {
        let mut g = GraphicsState::default();
        g.targets.NumRenderTargets = 2;
        g.targets.RTFormats[0] = DXGI_FORMAT_R10G10B10A2_UNORM;
        g.targets.RTFormats[1] = DXGI_FORMAT_R8_UINT;
        g.depth_format = DXGI_FORMAT_D32_FLOAT;
        g.sample_mask = 0x55;
        g.rasterizer.CullMode = D3D12_CULL_MODE_NONE;
        g.blend.RenderTarget[0].BlendEnable = true.into();
        g.blend.RenderTarget[0].SrcBlend = D3D12_BLEND_SRC_ALPHA;
        g.names = vec![c"POSITION".to_owned()];
        g.inputs = vec![D3D12_INPUT_ELEMENT_DESC {
            SemanticName: PCSTR(g.names[0].as_ptr().cast()),
            Format: DXGI_FORMAT_R32G32B32_FLOAT,
            ..Default::default()
        }];
        let title = g.blend;
        // The integer target does not blend in the title's pipeline.
        assert!(g.integer_targets_do_not_blend());
        assert!(!g.blend.RenderTarget[1].BlendEnable.as_bool());

        // Float colour in both slots, no depth view bound: both blend, as
        // the title said; the depth format stays the title's.
        let bound = formats_for(&g.formats(), &[26, 26, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(bound, [26, 26, 0, 0, 0, 0, 0, 0, 40]);
        let v = g.with_formats(&bound);
        assert_eq!(v.formats(), bound);
        assert_eq!(v.targets.NumRenderTargets, 2);
        assert_eq!(v.depth_format, DXGI_FORMAT_D32_FLOAT);
        assert_eq!(format!("{:?}", v.blend), format!("{title:?}"));
        assert_ne!(v.describe(), g.describe());
        assert_eq!(
            (v.sample_mask, v.rasterizer.CullMode),
            (0x55, D3D12_CULL_MODE_NONE)
        );
        assert_eq!(format!("{:?}", v.depth), format!("{:?}", g.depth));
        // Its input elements name its own copies of the semantic names.
        assert_eq!(v.inputs.len(), 1);
        assert_eq!(v.inputs[0].SemanticName.0, v.names[0].as_ptr().cast::<u8>());
        assert_ne!(v.inputs[0].SemanticName.0, g.inputs[0].SemanticName.0);
        assert_eq!(v.inputs[0].Format, DXGI_FORMAT_R32G32B32_FLOAT);
        assert_eq!((v.slots(), v.elements().len()), (g.slots(), 1));

        // An integer target where the title declared a blended one of
        // another kind: off for it there, on again in the slot that does
        // not hold integers now.
        let bound = [36, 24, 0, 0, 0, 0, 0, 0, 40];
        let v = g.with_formats(&bound);
        assert_eq!(v.formats(), bound);
        assert!(!v.blend.RenderTarget[0].BlendEnable.as_bool());
        assert!(v.blend.RenderTarget[1].BlendEnable.as_bool());
        assert_eq!(v.blend.RenderTarget[1].SrcBlend, D3D12_BLEND_SRC_ALPHA);
        // A state made from that one starts from the title's state too.
        assert_eq!(
            format!("{:?}", v.with_formats(&g.formats()).blend),
            format!("{:?}", g.blend)
        );

        // A gap in the bound views keeps its slot; the same formats give
        // the same name.
        let bound = [0, 28, 0, 0, 0, 0, 0, 0, 40];
        let v = g.with_formats(&bound);
        assert_eq!((v.formats(), v.targets.NumRenderTargets), (bound, 2));
        assert_eq!(g.with_formats(&g.formats()).formats(), g.formats());
        assert_eq!(v.describe(), g.with_formats(&bound).describe());
    }

    #[test]
    fn gpu_a_mesh_pipeline_loads_from_the_library() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        if !host.mesh_shaders() {
            eprintln!("no host mesh shader support; skipped");
            return;
        }
        let Some(dxc) = dxc() else {
            eprintln!("no PC dxc.exe; skipped");
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let ms = compile(&dxc, dir.path(), MS, "ms_6_5");
        let ps = compile(&dxc, dir.path(), PS, "ps_6_5");
        let (root, root_blob) = root_signature(&host.device, &[], &[], false).unwrap();
        let mut g = GraphicsState::default();
        // This pipeline has only a color target, with no depth buffer.
        g.depth.DepthEnable = false.into();
        g.targets.NumRenderTargets = 1;
        g.targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        let name = super::super::library::name("mesh test", &root_blob, &[&ms, &ps], &g.describe());
        mesh_pipeline(&host.device, &root, code(&ms), code(&ps), &g, false, &name).expect("made");
        let loaded = super::super::library::LOADED.load(Ordering::Relaxed);
        mesh_pipeline(&host.device, &root, code(&ms), code(&ps), &g, false, &name)
            .expect("made again");
        assert!(
            super::super::library::LOADED.load(Ordering::Relaxed) > loaded,
            "the mesh pipeline was compiled again instead of loaded from the library"
        );
    }

    const VS: &str = "float4 main(uint i : SV_VertexID) : SV_Position {
        float2 p = float2((i << 1) & 2, i & 2);
        return float4(p * 2.0 - 1.0, 0.5, 1.0);
    }";

    /// A graphics pipeline with `DepthBoundsTestEnable` loads back from the
    /// pipeline library and culls or passes fragments according to
    /// `OMSetDepthBounds` (including across a command-list cut).
    #[test]
    fn gpu_depth_bounds_pipeline_loads_and_filters_draws() {
        let Some(host) = host() else {
            return;
        };
        if !host.depth_bounds() {
            eprintln!("no host depth bounds support; skipped");
            return;
        }
        let Some(dxc) = dxc() else {
            eprintln!("no PC dxc.exe; skipped");
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let vs = compile(&dxc, dir.path(), VS, "vs_6_5");
        let ps = compile(&dxc, dir.path(), PS, "ps_6_5");
        let (root, root_blob) = root_signature(&host.device, &[], &[], false).unwrap();

        let mut g = GraphicsState::default();
        // Subobject 21 (`DEPTH_STENCIL1`) with `DepthBoundsTestEnable = true`,
        // depth test itself off so only depth bounds gates the draw.
        #[repr(C, align(8))]
        struct Sub21(u32, D3D12_DEPTH_STENCIL_DESC1);
        let sub = Sub21(
            21,
            D3D12_DEPTH_STENCIL_DESC1 {
                DepthEnable: false.into(),
                DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ZERO,
                DepthFunc: D3D12_COMPARISON_FUNC_ALWAYS,
                DepthBoundsTestEnable: true.into(),
                ..Default::default()
            },
        );
        // SAFETY: `sub` is a complete subobject 21.
        unsafe { g.read(21, (&raw const sub).cast()) };
        assert!(g.depth_bounds);
        assert!(g.describe().contains("depth-bounds"));
        g.rasterizer.CullMode = D3D12_CULL_MODE_NONE;
        g.targets.NumRenderTargets = 1;
        g.targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        g.depth_format = DXGI_FORMAT_D32_FLOAT;

        let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            // SAFETY: borrowed pointer, never released by the descriptor.
            pRootSignature: unsafe { std::mem::transmute_copy(&root) },
            VS: code(&vs),
            PS: code(&ps),
            BlendState: g.blend,
            SampleMask: g.sample_mask,
            RasterizerState: g.rasterizer,
            DepthStencilState: g.depth,
            IBStripCutValue: g.strip_cut,
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            NumRenderTargets: 1,
            RTVFormats: g.targets.RTFormats,
            DSVFormat: g.depth_format,
            SampleDesc: g.samples,
            ..Default::default()
        };
        let name = super::super::library::name(
            "graphics depth-bounds test",
            &root_blob,
            &[&vs, &ps],
            &g.describe(),
        );
        let pso = graphics_depth_bounds_pipeline(&host.device, &root, &desc, g.depth1(), &name)
            .expect("depth-bounds PSO made");
        let loaded = super::super::library::LOADED.load(Ordering::Relaxed);
        graphics_depth_bounds_pipeline(&host.device, &root, &desc, g.depth1(), &name)
            .expect("depth-bounds PSO made again");
        assert!(
            super::super::library::LOADED.load(Ordering::Relaxed) > loaded,
            "the depth-bounds pipeline was compiled again instead of loaded from the library"
        );

        // Execute two draws against a depth buffer cleared to 0.5:
        // 1) bounds [0.6, 1.0] -> rejected (target stays 0)
        // 2) bounds [0.4, 0.6] replayed onto a fresh HostList -> passes (target becomes 255)
        let make_tex = |format, flags, state, clear: D3D12_CLEAR_VALUE| {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let rd = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 4,
                Height: 4,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Flags: flags,
                ..Default::default()
            };
            let mut out: Option<ID3D12Resource> = None;
            // SAFETY: valid heap and resource descriptions.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &rd,
                        state,
                        Some(&clear),
                        &mut out,
                    )
                    .unwrap();
            }
            out.unwrap()
        };
        let color = make_tex(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_CLEAR_VALUE {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                Anonymous: D3D12_CLEAR_VALUE_0 { Color: [0.0; 4] },
            },
        );
        let depth = make_tex(
            DXGI_FORMAT_D32_FLOAT,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_CLEAR_VALUE {
                Format: DXGI_FORMAT_D32_FLOAT,
                Anonymous: D3D12_CLEAR_VALUE_0 {
                    DepthStencil: D3D12_DEPTH_STENCIL_VALUE {
                        Depth: 0.5,
                        Stencil: 0,
                    },
                },
            },
        );
        let readback = {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_READBACK,
                ..Default::default()
            };
            let rd = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 1024,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut out: Option<ID3D12Resource> = None;
            // SAFETY: valid readback buffer description.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &rd,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        None,
                        &mut out,
                    )
                    .unwrap();
            }
            out.unwrap()
        };

        let run_draw = |min: f32, max: f32| -> u8 {
            let mut state = crate::draw::State::default();
            let first_list = host.new_list().unwrap();
            state.set_depth_bounds(&first_list, min, max);
            first_list.close();
            // Replay onto a second host list, exercising `State::replay`.
            let list = host.new_list().unwrap();
            state.replay(&list);
            let rtv = host.rtv(Some(&color), None);
            let dsv = host.dsv(&depth, None);
            let vp = D3D12_VIEWPORT {
                TopLeftX: 0.0,
                TopLeftY: 0.0,
                Width: 4.0,
                Height: 4.0,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            };
            let rect = windows::Win32::Foundation::RECT {
                left: 0,
                top: 0,
                right: 4,
                bottom: 4,
            };
            // SAFETY: open command list, live resources and views.
            unsafe {
                list.list.ClearRenderTargetView(rtv, &[0.0; 4], None);
                list.list
                    .ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, 0.5, 0, None);
                list.list
                    .OMSetRenderTargets(1, Some(&rtv), false, Some(&dsv));
                list.list.RSSetViewports(&[vp]);
                list.list.RSSetScissorRects(&[rect]);
                list.list.SetGraphicsRootSignature(&root);
                list.list.SetPipelineState(&pso);
                list.list.IASetPrimitiveTopology(
                    windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
                );
                list.list.DrawInstanced(3, 1, 0, 0);
                list.list.ResourceBarrier(&[crate::host::transition(
                    &color,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                let dst = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&readback),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                                Width: 4,
                                Height: 4,
                                Depth: 1,
                                RowPitch: 256,
                            },
                        },
                    },
                };
                let src = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&color),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        SubresourceIndex: 0,
                    },
                };
                list.list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                list.list.ResourceBarrier(&[crate::host::transition(
                    &color,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                )]);
            }
            list.close();
            host.execute(&[&list]);
            let mut ptr = std::ptr::null_mut();
            // SAFETY: `execute` waited for the GPU; readback holds 1024 bytes.
            unsafe {
                readback.Map(0, None, Some(&mut ptr)).unwrap();
                let pixel = *ptr.cast::<u8>();
                readback.Unmap(0, None);
                pixel
            }
        };

        assert_eq!(
            run_draw(0.6, 1.0),
            0,
            "depth 0.5 outside [0.6, 1.0] must be rejected"
        );
        assert_eq!(
            run_draw(0.4, 0.6),
            255,
            "depth 0.5 inside [0.4, 0.6] must pass"
        );
    }
}
