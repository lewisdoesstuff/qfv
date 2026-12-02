//! [`GraphicsState`] from and to the neutral [`PsoState`] of victory-decode,
//! which reads the title's stream and keeps the words a state is recorded
//! as; this builds the D3D12 descriptions from it and back.

use std::ffi::{CStr, CString};

use victory_decode::pso::{
    Blend, DepthStencil, InputElement, PsoState, Raster, StencilFace, TargetBlend, subobject_len,
};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{BOOL, PCSTR};

use super::GraphicsState;

fn flag(b: BOOL) -> u32 {
    b.0 as u32
}

fn bool_(v: u32) -> BOOL {
    BOOL(v as i32)
}

fn blend(b: &D3D12_BLEND_DESC) -> Blend {
    Blend {
        alpha_to_coverage: flag(b.AlphaToCoverageEnable),
        independent: flag(b.IndependentBlendEnable),
        targets: b.RenderTarget.map(|t| TargetBlend {
            enable: flag(t.BlendEnable),
            logic_op_enable: flag(t.LogicOpEnable),
            src: t.SrcBlend.0 as u32,
            dest: t.DestBlend.0 as u32,
            op: t.BlendOp.0 as u32,
            src_alpha: t.SrcBlendAlpha.0 as u32,
            dest_alpha: t.DestBlendAlpha.0 as u32,
            op_alpha: t.BlendOpAlpha.0 as u32,
            logic_op: t.LogicOp.0 as u32,
            write_mask: t.RenderTargetWriteMask,
        }),
    }
}

fn host_blend(b: &Blend) -> D3D12_BLEND_DESC {
    D3D12_BLEND_DESC {
        AlphaToCoverageEnable: bool_(b.alpha_to_coverage),
        IndependentBlendEnable: bool_(b.independent),
        RenderTarget: b.targets.map(|t| D3D12_RENDER_TARGET_BLEND_DESC {
            BlendEnable: bool_(t.enable),
            LogicOpEnable: bool_(t.logic_op_enable),
            SrcBlend: D3D12_BLEND(t.src as i32),
            DestBlend: D3D12_BLEND(t.dest as i32),
            BlendOp: D3D12_BLEND_OP(t.op as i32),
            SrcBlendAlpha: D3D12_BLEND(t.src_alpha as i32),
            DestBlendAlpha: D3D12_BLEND(t.dest_alpha as i32),
            BlendOpAlpha: D3D12_BLEND_OP(t.op_alpha as i32),
            LogicOp: D3D12_LOGIC_OP(t.logic_op as i32),
            RenderTargetWriteMask: t.write_mask,
        }),
    }
}

fn raster(r: &D3D12_RASTERIZER_DESC) -> Raster {
    Raster {
        fill_mode: r.FillMode.0 as u32,
        cull_mode: r.CullMode.0 as u32,
        front_counter_clockwise: flag(r.FrontCounterClockwise),
        depth_bias: r.DepthBias,
        depth_bias_clamp: r.DepthBiasClamp,
        slope_scaled_depth_bias: r.SlopeScaledDepthBias,
        depth_clip: flag(r.DepthClipEnable),
        multisample: flag(r.MultisampleEnable),
        antialiased_line: flag(r.AntialiasedLineEnable),
        forced_sample_count: r.ForcedSampleCount,
        conservative: r.ConservativeRaster.0 as u32,
    }
}

fn host_raster(r: &Raster) -> D3D12_RASTERIZER_DESC {
    D3D12_RASTERIZER_DESC {
        FillMode: D3D12_FILL_MODE(r.fill_mode as i32),
        CullMode: D3D12_CULL_MODE(r.cull_mode as i32),
        FrontCounterClockwise: bool_(r.front_counter_clockwise),
        DepthBias: r.depth_bias,
        DepthBiasClamp: r.depth_bias_clamp,
        SlopeScaledDepthBias: r.slope_scaled_depth_bias,
        DepthClipEnable: bool_(r.depth_clip),
        MultisampleEnable: bool_(r.multisample),
        AntialiasedLineEnable: bool_(r.antialiased_line),
        ForcedSampleCount: r.forced_sample_count,
        ConservativeRaster: D3D12_CONSERVATIVE_RASTERIZATION_MODE(r.conservative as i32),
    }
}

fn face(f: &D3D12_DEPTH_STENCILOP_DESC) -> StencilFace {
    StencilFace {
        fail_op: f.StencilFailOp.0 as u32,
        depth_fail_op: f.StencilDepthFailOp.0 as u32,
        pass_op: f.StencilPassOp.0 as u32,
        func: f.StencilFunc.0 as u32,
    }
}

fn host_face(f: &StencilFace) -> D3D12_DEPTH_STENCILOP_DESC {
    D3D12_DEPTH_STENCILOP_DESC {
        StencilFailOp: D3D12_STENCIL_OP(f.fail_op as i32),
        StencilDepthFailOp: D3D12_STENCIL_OP(f.depth_fail_op as i32),
        StencilPassOp: D3D12_STENCIL_OP(f.pass_op as i32),
        StencilFunc: D3D12_COMPARISON_FUNC(f.func as i32),
    }
}

fn depth(d: &D3D12_DEPTH_STENCIL_DESC) -> DepthStencil {
    DepthStencil {
        depth_enable: flag(d.DepthEnable),
        depth_write_mask: d.DepthWriteMask.0 as u32,
        depth_func: d.DepthFunc.0 as u32,
        stencil_enable: flag(d.StencilEnable),
        stencil_read_mask: d.StencilReadMask,
        stencil_write_mask: d.StencilWriteMask,
        front: face(&d.FrontFace),
        back: face(&d.BackFace),
    }
}

fn host_depth(d: &DepthStencil) -> D3D12_DEPTH_STENCIL_DESC {
    D3D12_DEPTH_STENCIL_DESC {
        DepthEnable: bool_(d.depth_enable),
        DepthWriteMask: D3D12_DEPTH_WRITE_MASK(d.depth_write_mask as i32),
        DepthFunc: D3D12_COMPARISON_FUNC(d.depth_func as i32),
        StencilEnable: bool_(d.stencil_enable),
        StencilReadMask: d.stencil_read_mask,
        StencilWriteMask: d.stencil_write_mask,
        FrontFace: host_face(&d.front),
        BackFace: host_face(&d.back),
    }
}

impl GraphicsState {
    /// The state as the neutral [`PsoState`] (the title's own blend state is
    /// not part of it: [`GraphicsState::integer_targets_do_not_blend`] keeps
    /// it beside).
    pub(super) fn to_pso(&self) -> PsoState {
        PsoState {
            blend: blend(&self.blend),
            sample_mask: self.sample_mask,
            raster: raster(&self.rasterizer),
            depth: depth(&self.depth),
            depth_bounds: self.depth_bounds,
            inputs: self
                .inputs
                .iter()
                .zip(&self.names)
                .map(|(e, name)| InputElement {
                    name: name.as_bytes().to_vec(),
                    index: e.SemanticIndex,
                    format: e.Format.0 as u32,
                    slot: e.InputSlot,
                    offset: e.AlignedByteOffset,
                    class: e.InputSlotClass.0 as u32,
                    step_rate: e.InstanceDataStepRate,
                })
                .collect(),
            strip_cut: self.strip_cut.0 as u32,
            topology: self.topology.0 as u32,
            target_formats: self.targets.RTFormats.map(|f| f.0 as u32),
            target_count: self.targets.NumRenderTargets,
            depth_format: self.depth_format.0 as u32,
            sample_count: self.samples.Count,
            sample_quality: self.samples.Quality,
        }
    }

    /// The D3D12 state of a neutral [`PsoState`]; `None` for an element
    /// name that cannot be a C string.
    pub(super) fn from_pso(p: &PsoState) -> Option<GraphicsState> {
        let mut g = GraphicsState {
            blend: host_blend(&p.blend),
            sample_mask: p.sample_mask,
            rasterizer: host_raster(&p.raster),
            depth: host_depth(&p.depth),
            depth_bounds: p.depth_bounds,
            strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE(p.strip_cut as i32),
            topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE(p.topology as i32),
            targets: D3D12_RT_FORMAT_ARRAY {
                RTFormats: p.target_formats.map(|f| DXGI_FORMAT(f as i32)),
                NumRenderTargets: p.target_count,
            },
            depth_format: DXGI_FORMAT(p.depth_format as i32),
            samples: DXGI_SAMPLE_DESC {
                Count: p.sample_count,
                Quality: p.sample_quality,
            },
            ..GraphicsState::default()
        };
        g.set_inputs(&p.inputs)?;
        Some(g)
    }

    /// Takes the input layout of `elements` (their names owned here, the
    /// elements pointing at them).
    fn set_inputs(&mut self, elements: &[InputElement]) -> Option<()> {
        self.names = elements
            .iter()
            .map(|e| CString::new(e.name.clone()).ok())
            .collect::<Option<_>>()?;
        // The names point into `names`, whose strings stay where they are.
        self.inputs = elements
            .iter()
            .zip(&self.names)
            .map(|(e, name)| D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(name.as_ptr().cast()),
                SemanticIndex: e.index,
                Format: DXGI_FORMAT(e.format as i32),
                InputSlot: e.slot,
                AlignedByteOffset: e.offset,
                InputSlotClass: D3D12_INPUT_CLASSIFICATION(e.class as i32),
                InstanceDataStepRate: e.step_rate,
            })
            .collect();
        Some(())
    }

    /// Takes in one subobject of a stream: its type, then its data at +4
    /// (+8 for those holding pointers). victory-decode reads it
    /// ([`PsoState::read`]); this keeps what that read.
    ///
    /// # Safety
    /// `at` points at a whole subobject of type `kind`.
    pub(crate) unsafe fn read(&mut self, kind: u32, at: *const u8) {
        let mut read = PsoState::default();
        if kind == 12 {
            // SAFETY: the caller passes a whole subobject.
            let layout = unsafe { at.add(8).cast::<D3D12_INPUT_LAYOUT_DESC>().read_unaligned() };
            if layout.pInputElementDescs.is_null() {
                return;
            }
            // SAFETY: the layout names `NumElements` elements, each with a
            // name that is a C string.
            let elements = unsafe {
                std::slice::from_raw_parts(layout.pInputElementDescs, layout.NumElements as usize)
            };
            read.set_inputs(elements.iter().map(|e| {
                InputElement {
                    // SAFETY: as above.
                    name: unsafe { CStr::from_ptr(e.SemanticName.0.cast()) }
                        .to_bytes()
                        .to_vec(),
                    index: e.SemanticIndex,
                    format: e.Format.0 as u32,
                    slot: e.InputSlot,
                    offset: e.AlignedByteOffset,
                    class: e.InputSlotClass.0 as u32,
                    step_rate: e.InstanceDataStepRate,
                }
            }));
            // Names from C strings hold no NUL.
            let _ = self.set_inputs(&read.inputs);
            return;
        }
        let Some(len) = subobject_len(kind) else {
            return;
        };
        // SAFETY: the caller passes a whole subobject of this kind, whose
        // data is `len` bytes.
        let data = unsafe { std::slice::from_raw_parts(at.add(4), len) };
        read.read(kind, data, crate::resource::target_format);
        match kind {
            8 => self.blend = host_blend(&read.blend),
            9 => self.sample_mask = read.sample_mask,
            10 => self.rasterizer = host_raster(&read.raster),
            11 | 21 => {
                self.depth = host_depth(&read.depth);
                self.depth_bounds = read.depth_bounds;
            }
            13 => self.strip_cut = D3D12_INDEX_BUFFER_STRIP_CUT_VALUE(read.strip_cut as i32),
            14 => self.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE(read.topology as i32),
            15 => {
                self.targets = D3D12_RT_FORMAT_ARRAY {
                    RTFormats: read.target_formats.map(|f| DXGI_FORMAT(f as i32)),
                    NumRenderTargets: read.target_count,
                };
            }
            16 => self.depth_format = DXGI_FORMAT(read.depth_format as i32),
            17 => {
                self.samples = DXGI_SAMPLE_DESC {
                    Count: read.sample_count,
                    Quality: read.sample_quality,
                };
            }
            _ => {}
        }
    }

    /// Everything the state holds, as words (field by field: the structures
    /// have padding), for the record `victory warm` makes pipelines from
    /// (`library::record`). [`GraphicsState::decode`] gives back a state
    /// whose [`describe`](GraphicsState::describe) is the same.
    pub(crate) fn encode(&self) -> Vec<u32> {
        self.to_pso().encode()
    }

    /// The state [`GraphicsState::encode`] wrote; `None` for words of
    /// another version, too few or too many.
    pub(crate) fn decode(words: &[u32]) -> Option<GraphicsState> {
        GraphicsState::from_pso(&PsoState::decode(words)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sub(kind: u32, data: &[u8]) -> Vec<u8> {
        let mut s = kind.to_le_bytes().to_vec();
        s.extend_from_slice(data);
        s
    }

    /// victory-decode's default state is this crate's: the same words and
    /// the same description, both ways.
    #[test]
    fn decode_default_state_is_the_host_default() {
        let g = GraphicsState::default();
        let via = GraphicsState::from_pso(&PsoState::default()).expect("a state");
        assert_eq!(via.describe(), g.describe());
        assert_eq!(via.encode(), g.encode());
        assert_eq!(g.to_pso(), PsoState::default());
    }

    /// Subobjects of a stream read through victory-decode land in the D3D12
    /// state as the old direct reads put them.
    #[test]
    fn stream_subobjects_land_in_the_host_state() {
        let mut g = GraphicsState::default();
        let mut blend = vec![0u8; 328];
        blend[4..8].copy_from_slice(&1u32.to_le_bytes());
        blend[8 + 3 * 40..8 + 3 * 40 + 4].copy_from_slice(&1u32.to_le_bytes());
        let mut depth = vec![0u8; 56];
        depth[0..4].copy_from_slice(&1u32.to_le_bytes());
        depth[52..56].copy_from_slice(&1u32.to_le_bytes());
        let mut targets = vec![0u8; 36];
        targets[0..4].copy_from_slice(&28u32.to_le_bytes());
        targets[4..8].copy_from_slice(&118u32.to_le_bytes());
        targets[32..36].copy_from_slice(&2u32.to_le_bytes());
        let subs = [
            sub(8, &blend),
            sub(9, &0x55u32.to_le_bytes()),
            sub(21, &depth),
            sub(14, &3u32.to_le_bytes()),
            sub(15, &targets),
            sub(16, &118u32.to_le_bytes()),
            sub(17, &[4, 0, 0, 0, 1, 0, 0, 0]),
            // An input layout without elements leaves the state alone.
            sub(12, &[0; 24]),
            sub(99, &[0; 8]),
        ];
        for s in &subs {
            let kind = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
            // SAFETY: a whole subobject (padded where the type holds none).
            unsafe { g.read(kind, s.as_ptr()) };
        }
        assert!(g.blend.IndependentBlendEnable.as_bool());
        assert!(g.blend.RenderTarget[3].BlendEnable.as_bool());
        assert_eq!(g.sample_mask, 0x55);
        assert!(g.depth_bounds);
        assert_eq!(g.topology.0, 3);
        assert_eq!(g.targets.NumRenderTargets, 2);
        assert_eq!(g.targets.RTFormats[0].0, 28);
        assert_eq!(
            g.targets.RTFormats[1].0, 45,
            "16-bit depth-stencil stands in"
        );
        assert_eq!(g.depth_format.0, 45);
        assert_eq!((g.samples.Count, g.samples.Quality), (4, 1));
        assert!(g.inputs.is_empty());
    }
}
