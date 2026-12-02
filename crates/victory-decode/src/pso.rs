//! E4: the title's pipeline state stream, decoded to plain data
//! ([`PsoState`]): blend, rasterizer, depth-stencil, input layout, topology
//! type, render target and depth formats, sample description. Reading the
//! stream's subobjects, and the words a recorded state is kept as (the
//! pipeline library keys on them, so [`PsoState::encode`] never changes
//! without a new [`STATE_VERSION`]).
//!
//! Enumerations are kept as the integers the title wrote, numbered as
//! D3D12 numbers them (the console's pipeline state is D3D12's, with the
//! console's formats), and booleans as the `u32` the title wrote (0 false,
//! anything else true), so a state written out and read back is bit for bit
//! the one read. Each host maps them to its own.

use crate::format::pc_format;

/// The version of [`PsoState::encode`]'s words: a change to them takes a
/// new one, and records of the old are passed over.
pub const STATE_VERSION: u32 = 1;

/// The most input elements a recorded state may hold.
const MAX_INPUTS: usize = 64;
/// The longest semantic name a recorded state may hold.
const MAX_NAME: usize = 256;

/// The blend state of one render target.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TargetBlend {
    /// Blending on (a boolean as written).
    pub enable: u32,
    /// Logic operation on (a boolean as written).
    pub logic_op_enable: u32,
    /// Source blend factor (D3D12_BLEND).
    pub src: u32,
    /// Destination blend factor.
    pub dest: u32,
    /// Blend operation (D3D12_BLEND_OP).
    pub op: u32,
    /// Source blend factor of alpha.
    pub src_alpha: u32,
    /// Destination blend factor of alpha.
    pub dest_alpha: u32,
    /// Blend operation of alpha.
    pub op_alpha: u32,
    /// The logic operation (D3D12_LOGIC_OP).
    pub logic_op: u32,
    /// The colour write mask (bit 0 red .. bit 3 alpha).
    pub write_mask: u8,
}

/// The blend state of the eight render targets.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Blend {
    /// Alpha to coverage on (a boolean as written).
    pub alpha_to_coverage: u32,
    /// Each target has its own state, not target 0's (a boolean as written).
    pub independent: u32,
    /// Per render target.
    pub targets: [TargetBlend; 8],
}

/// The rasterizer state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Raster {
    /// Fill mode (D3D12_FILL_MODE).
    pub fill_mode: u32,
    /// Cull mode (D3D12_CULL_MODE).
    pub cull_mode: u32,
    /// Counter-clockwise faces are front (a boolean as written).
    pub front_counter_clockwise: u32,
    /// The depth bias.
    pub depth_bias: i32,
    /// The depth bias clamp.
    pub depth_bias_clamp: f32,
    /// The slope scaled depth bias.
    pub slope_scaled_depth_bias: f32,
    /// Depth clip on (a boolean as written).
    pub depth_clip: u32,
    /// Multisample rasterization on (a boolean as written).
    pub multisample: u32,
    /// Antialiased lines on (a boolean as written).
    pub antialiased_line: u32,
    /// The forced sample count.
    pub forced_sample_count: u32,
    /// Conservative rasterization (D3D12_CONSERVATIVE_RASTERIZATION_MODE).
    pub conservative: u32,
}

/// What the stencil test does for one face.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StencilFace {
    /// On stencil test failure (D3D12_STENCIL_OP).
    pub fail_op: u32,
    /// On depth test failure.
    pub depth_fail_op: u32,
    /// On pass.
    pub pass_op: u32,
    /// The comparison (D3D12_COMPARISON_FUNC).
    pub func: u32,
}

/// The depth and stencil state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DepthStencil {
    /// Depth test on (a boolean as written).
    pub depth_enable: u32,
    /// Depth writes (D3D12_DEPTH_WRITE_MASK: 0 none, 1 all).
    pub depth_write_mask: u32,
    /// The depth comparison (D3D12_COMPARISON_FUNC).
    pub depth_func: u32,
    /// Stencil test on (a boolean as written).
    pub stencil_enable: u32,
    /// The stencil read mask.
    pub stencil_read_mask: u8,
    /// The stencil write mask.
    pub stencil_write_mask: u8,
    /// Front faces.
    pub front: StencilFace,
    /// Back faces.
    pub back: StencilFace,
}

/// One input layout element.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InputElement {
    /// The semantic name (no NUL byte).
    pub name: Vec<u8>,
    /// The semantic index.
    pub index: u32,
    /// The format, as the host has it.
    pub format: u32,
    /// The vertex buffer slot.
    pub slot: u32,
    /// The byte offset in the vertex (0xffffffff: after the previous
    /// element of the slot).
    pub offset: u32,
    /// Per vertex 0, per instance 1 (D3D12_INPUT_CLASSIFICATION).
    pub class: u32,
    /// The instance data step rate.
    pub step_rate: u32,
}

/// A graphics pipeline's state as a title's stream gives it. Subobjects the
/// stream leaves out keep the defaults ([`PsoState::default`], D3D12's).
#[derive(Debug, Clone, PartialEq)]
pub struct PsoState {
    /// Blend state.
    pub blend: Blend,
    /// The sample mask.
    pub sample_mask: u32,
    /// Rasterizer state.
    pub raster: Raster,
    /// Depth and stencil state.
    pub depth: DepthStencil,
    /// The depth bounds test is on.
    pub depth_bounds: bool,
    /// The input layout, formats as the host has them.
    pub inputs: Vec<InputElement>,
    /// The index buffer strip cut value (D3D12_INDEX_BUFFER_STRIP_CUT_VALUE
    /// as written).
    pub strip_cut: u32,
    /// The primitive topology type (D3D12_PRIMITIVE_TOPOLOGY_TYPE, with the
    /// console's own types).
    pub topology: u32,
    /// The render target formats, as the host has them (slots past
    /// [`target_count`](PsoState::target_count) as the title left them).
    pub target_formats: [u32; 8],
    /// The number of render targets.
    pub target_count: u32,
    /// The depth format, as the host has it (0: none).
    pub depth_format: u32,
    /// The sample count.
    pub sample_count: u32,
    /// The sample quality.
    pub sample_quality: u32,
}

impl Default for PsoState {
    fn default() -> Self {
        let target = TargetBlend {
            enable: 0,
            logic_op_enable: 0,
            src: 2,
            dest: 1,
            op: 1,
            src_alpha: 2,
            dest_alpha: 1,
            op_alpha: 1,
            logic_op: 4,
            write_mask: 0xf,
        };
        let keep = StencilFace {
            fail_op: 1,
            depth_fail_op: 1,
            pass_op: 1,
            func: 8,
        };
        PsoState {
            blend: Blend {
                alpha_to_coverage: 0,
                independent: 0,
                targets: [target; 8],
            },
            sample_mask: u32::MAX,
            raster: Raster {
                fill_mode: 3,
                cull_mode: 3,
                front_counter_clockwise: 0,
                depth_bias: 0,
                depth_bias_clamp: 0.0,
                slope_scaled_depth_bias: 0.0,
                depth_clip: 1,
                multisample: 0,
                antialiased_line: 0,
                forced_sample_count: 0,
                conservative: 0,
            },
            depth: DepthStencil {
                depth_enable: 1,
                depth_write_mask: 1,
                depth_func: 2,
                stencil_enable: 0,
                stencil_read_mask: 0xff,
                stencil_write_mask: 0xff,
                front: keep,
                back: keep,
            },
            depth_bounds: false,
            inputs: Vec::new(),
            strip_cut: 0,
            topology: 0,
            target_formats: [0; 8],
            target_count: 0,
            depth_format: 0,
            sample_count: 1,
            sample_quality: 0,
        }
    }
}

/// The subobject types of a pipeline state stream (D3D12_PIPELINE_STATE_SUBOBJECT_TYPE).
mod kind {
    pub const BLEND: u32 = 8;
    pub const SAMPLE_MASK: u32 = 9;
    pub const RASTERIZER: u32 = 10;
    pub const DEPTH_STENCIL: u32 = 11;
    pub const STRIP_CUT: u32 = 13;
    pub const TOPOLOGY: u32 = 14;
    pub const RENDER_TARGETS: u32 = 15;
    pub const DEPTH_FORMAT: u32 = 16;
    pub const SAMPLE_DESC: u32 = 17;
    pub const DEPTH_STENCIL1: u32 = 21;
}

/// The size in bytes of the data of the stream subobject of type `kind`
/// that [`PsoState::read`] takes (the data starts 4 bytes after the type):
/// `None` for the input layout, which holds pointers ([`PsoState::set_inputs`])
/// and for the types the state does not take.
pub fn subobject_len(kind: u32) -> Option<usize> {
    Some(match kind {
        kind::BLEND => 328,
        kind::SAMPLE_MASK | kind::STRIP_CUT | kind::TOPOLOGY | kind::DEPTH_FORMAT => 4,
        kind::RASTERIZER => 44,
        kind::DEPTH_STENCIL => 52,
        kind::DEPTH_STENCIL1 => 56,
        kind::RENDER_TARGETS => 36,
        kind::SAMPLE_DESC => 8,
        _ => return None,
    })
}

/// The little-endian word at byte `at` of `data` (the caller checked the
/// length).
fn word(data: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]])
}

fn stencil_face(data: &[u8], at: usize) -> StencilFace {
    StencilFace {
        fail_op: word(data, at),
        depth_fail_op: word(data, at + 4),
        pass_op: word(data, at + 8),
        func: word(data, at + 12),
    }
}

/// D3D12_DEPTH_STENCIL_DESC (the first 52 bytes of D3D12_DEPTH_STENCIL_DESC1).
fn depth_stencil(data: &[u8]) -> DepthStencil {
    DepthStencil {
        depth_enable: word(data, 0),
        depth_write_mask: word(data, 4),
        depth_func: word(data, 8),
        stencil_enable: word(data, 12),
        stencil_read_mask: data[16],
        stencil_write_mask: data[17],
        front: stencil_face(data, 20),
        back: stencil_face(data, 36),
    }
}

impl PsoState {
    /// Takes in one subobject of a stream: its type and its `data` (at least
    /// [`subobject_len`] bytes; shorter data, the input layout and types the
    /// state does not take leave the state as it is). `target_format` maps
    /// the PC format of each render target to the one the host draws into
    /// (a target format the host refuses becomes its stand-in).
    pub fn read(&mut self, kind: u32, data: &[u8], target_format: impl Fn(u32) -> u32) {
        match subobject_len(kind) {
            Some(len) if data.len() >= len => {}
            _ => return,
        }
        match kind {
            kind::BLEND => {
                self.blend.alpha_to_coverage = word(data, 0);
                self.blend.independent = word(data, 4);
                for (i, t) in self.blend.targets.iter_mut().enumerate() {
                    let at = 8 + i * 40;
                    *t = TargetBlend {
                        enable: word(data, at),
                        logic_op_enable: word(data, at + 4),
                        src: word(data, at + 8),
                        dest: word(data, at + 12),
                        op: word(data, at + 16),
                        src_alpha: word(data, at + 20),
                        dest_alpha: word(data, at + 24),
                        op_alpha: word(data, at + 28),
                        logic_op: word(data, at + 32),
                        write_mask: data[at + 36],
                    };
                }
            }
            kind::SAMPLE_MASK => self.sample_mask = word(data, 0),
            kind::RASTERIZER => {
                self.raster = Raster {
                    fill_mode: word(data, 0),
                    cull_mode: word(data, 4),
                    front_counter_clockwise: word(data, 8),
                    depth_bias: word(data, 12) as i32,
                    depth_bias_clamp: f32::from_bits(word(data, 16)),
                    slope_scaled_depth_bias: f32::from_bits(word(data, 20)),
                    depth_clip: word(data, 24),
                    multisample: word(data, 28),
                    antialiased_line: word(data, 32),
                    forced_sample_count: word(data, 36),
                    conservative: word(data, 40),
                };
            }
            kind::DEPTH_STENCIL => {
                self.depth = depth_stencil(data);
                self.depth_bounds = false;
            }
            kind::DEPTH_STENCIL1 => {
                self.depth = depth_stencil(data);
                self.depth_bounds = word(data, 52) != 0;
            }
            kind::STRIP_CUT => self.strip_cut = word(data, 0),
            kind::TOPOLOGY => self.topology = word(data, 0),
            kind::RENDER_TARGETS => {
                for (i, f) in self.target_formats.iter_mut().enumerate() {
                    *f = target_format(pc_format(word(data, i * 4)));
                }
                self.target_count = word(data, 32);
            }
            kind::DEPTH_FORMAT => self.depth_format = pc_format(word(data, 0)),
            kind::SAMPLE_DESC => {
                self.sample_count = word(data, 0);
                self.sample_quality = word(data, 4);
            }
            _ => {}
        }
    }

    /// Takes in the input layout subobject, which the caller has read
    /// through its pointers: the elements' formats become PC formats.
    pub fn set_inputs(&mut self, elements: impl IntoIterator<Item = InputElement>) {
        self.inputs = elements
            .into_iter()
            .map(|e| InputElement {
                format: pc_format(e.format),
                ..e
            })
            .collect();
    }

    /// Everything the state holds, as words (field by field), for the
    /// record `victory warm` makes pipelines from. [`PsoState::decode`]
    /// gives back the same state.
    pub fn encode(&self) -> Vec<u32> {
        let mut w = vec![STATE_VERSION];
        let b = &self.blend;
        w.extend([b.alpha_to_coverage, b.independent]);
        for t in &b.targets {
            w.extend([
                t.enable,
                t.logic_op_enable,
                t.src,
                t.dest,
                t.op,
                t.src_alpha,
                t.dest_alpha,
                t.op_alpha,
                t.logic_op,
                u32::from(t.write_mask),
            ]);
        }
        w.push(self.sample_mask);
        let r = &self.raster;
        w.extend([
            r.fill_mode,
            r.cull_mode,
            r.front_counter_clockwise,
            r.depth_bias as u32,
            r.depth_bias_clamp.to_bits(),
            r.slope_scaled_depth_bias.to_bits(),
            r.depth_clip,
            r.multisample,
            r.antialiased_line,
            r.forced_sample_count,
            r.conservative,
        ]);
        let d = &self.depth;
        w.extend([
            d.depth_enable,
            d.depth_write_mask,
            d.depth_func,
            d.stencil_enable,
            u32::from(d.stencil_read_mask),
            u32::from(d.stencil_write_mask),
        ]);
        for f in [&d.front, &d.back] {
            w.extend([f.fail_op, f.depth_fail_op, f.pass_op, f.func]);
        }
        w.push(self.inputs.len() as u32);
        for e in &self.inputs {
            w.push(e.name.len() as u32);
            w.extend(e.name.chunks(4).map(|c| {
                let mut word = [0u8; 4];
                word[..c.len()].copy_from_slice(c);
                u32::from_le_bytes(word)
            }));
            w.extend([e.index, e.format, e.slot, e.offset, e.class, e.step_rate]);
        }
        w.extend([self.strip_cut, self.topology]);
        w.extend(self.target_formats);
        w.extend([
            self.target_count,
            self.depth_format,
            self.sample_count,
            self.sample_quality,
        ]);
        // The depth bounds test (fork c96b4f2): one more word, only when on,
        // so records made before it still decode.
        if self.depth_bounds {
            w.push(1);
        }
        w
    }

    /// The state [`PsoState::encode`] wrote; `None` for words of another
    /// version, too few or too many, or damaged.
    pub fn decode(words: &[u32]) -> Option<PsoState> {
        let mut at = 0usize;
        let mut next = || {
            let v = *words.get(at)?;
            at += 1;
            Some(v)
        };
        if next()? != STATE_VERSION {
            return None;
        }
        let mut g = PsoState::default();
        g.blend.alpha_to_coverage = next()?;
        g.blend.independent = next()?;
        for t in &mut g.blend.targets {
            t.enable = next()?;
            t.logic_op_enable = next()?;
            t.src = next()?;
            t.dest = next()?;
            t.op = next()?;
            t.src_alpha = next()?;
            t.dest_alpha = next()?;
            t.op_alpha = next()?;
            t.logic_op = next()?;
            t.write_mask = u8::try_from(next()?).ok()?;
        }
        g.sample_mask = next()?;
        let r = &mut g.raster;
        r.fill_mode = next()?;
        r.cull_mode = next()?;
        r.front_counter_clockwise = next()?;
        r.depth_bias = next()? as i32;
        r.depth_bias_clamp = f32::from_bits(next()?);
        r.slope_scaled_depth_bias = f32::from_bits(next()?);
        r.depth_clip = next()?;
        r.multisample = next()?;
        r.antialiased_line = next()?;
        r.forced_sample_count = next()?;
        r.conservative = next()?;
        let d = &mut g.depth;
        d.depth_enable = next()?;
        d.depth_write_mask = next()?;
        d.depth_func = next()?;
        d.stencil_enable = next()?;
        d.stencil_read_mask = u8::try_from(next()?).ok()?;
        d.stencil_write_mask = u8::try_from(next()?).ok()?;
        for f in [&mut d.front, &mut d.back] {
            f.fail_op = next()?;
            f.depth_fail_op = next()?;
            f.pass_op = next()?;
            f.func = next()?;
        }
        let inputs = next()? as usize;
        if inputs > MAX_INPUTS {
            return None;
        }
        for _ in 0..inputs {
            let len = next()? as usize;
            if len > MAX_NAME {
                return None;
            }
            let mut name = Vec::with_capacity(len.next_multiple_of(4));
            for _ in 0..len.div_ceil(4) {
                name.extend(next()?.to_le_bytes());
            }
            name.truncate(len);
            if name.contains(&0) {
                return None;
            }
            g.inputs.push(InputElement {
                name,
                index: next()?,
                format: next()?,
                slot: next()?,
                offset: next()?,
                class: next()?,
                step_rate: next()?,
            });
        }
        g.strip_cut = next()?;
        g.topology = next()?;
        for f in &mut g.target_formats {
            *f = next()?;
        }
        g.target_count = next()?;
        g.depth_format = next()?;
        g.sample_count = next()?;
        g.sample_quality = next()?;
        match next() {
            None => {}
            Some(1) => g.depth_bounds = true,
            Some(_) => return None,
        }
        (at == words.len()).then_some(g)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GOLDEN_DEFAULT: [u32; 124] = [
        1, 0, 0, 0, 0, 2, 1, 1, 2, 1, 1, 4, 15, 0, 0, 2, 1, 1, 2, 1, 1, 4, 15, 0, 0, 2, 1, 1, 2, 1,
        1, 4, 15, 0, 0, 2, 1, 1, 2, 1, 1, 4, 15, 0, 0, 2, 1, 1, 2, 1, 1, 4, 15, 0, 0, 2, 1, 1, 2,
        1, 1, 4, 15, 0, 0, 2, 1, 1, 2, 1, 1, 4, 15, 0, 0, 2, 1, 1, 2, 1, 1, 4, 15, 4294967295, 3,
        3, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 2, 0, 255, 255, 1, 1, 1, 8, 1, 1, 1, 8, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 1, 0,
    ];

    const GOLDEN_RICH: [u32; 142] = [
        1, 0, 1, 0, 0, 2, 1, 1, 2, 1, 1, 4, 15, 0, 0, 2, 1, 1, 2, 1, 1, 4, 15, 0, 0, 2, 1, 1, 2, 1,
        1, 4, 15, 1, 0, 5, 1, 1, 2, 1, 1, 4, 7, 0, 0, 2, 1, 1, 2, 1, 1, 4, 15, 0, 0, 2, 1, 1, 2, 1,
        1, 4, 15, 0, 0, 2, 1, 1, 2, 1, 1, 4, 15, 0, 0, 2, 1, 1, 2, 1, 1, 4, 15, 15, 3, 1, 0,
        4294967293, 0, 1069547520, 1, 0, 0, 0, 0, 1, 1, 2, 1, 60, 255, 1, 1, 1, 8, 1, 1, 7, 8, 2,
        8, 1230196560, 1313818964, 0, 6, 0, 4294967295, 0, 0, 8, 1129858388, 1146244943, 1, 6, 1,
        4294967295, 0, 0, 2, 19, 10, 24, 0, 0, 0, 0, 0, 0, 2, 20, 4, 0,
    ];

    const GOLDEN_BOUNDS: [u32; 134] = [
        1, 0, 0, 0, 0, 2, 1, 1, 2, 1, 1, 4, 15, 0, 0, 2, 1, 1, 2, 1, 1, 4, 15, 0, 0, 2, 1, 1, 2, 1,
        1, 4, 15, 0, 0, 2, 1, 1, 2, 1, 1, 4, 15, 0, 0, 2, 1, 1, 2, 1, 1, 4, 15, 0, 0, 2, 1, 1, 2,
        1, 1, 4, 15, 0, 0, 2, 1, 1, 2, 1, 1, 4, 15, 0, 0, 2, 1, 1, 2, 1, 1, 4, 15, 4294967295, 3,
        3, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 2, 0, 255, 255, 1, 1, 1, 8, 1, 1, 1, 8, 1, 5,
        1330401091, 82, 1, 28, 2, 12, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1,
    ];

    const GOLDEN_READ: [u32; 125] = [
        1, 1, 1, 0, 0, 2, 1, 1, 5, 6, 3, 4, 15, 1, 0, 3, 2, 2, 5, 6, 3, 4, 14, 0, 0, 4, 3, 3, 5, 6,
        3, 4, 13, 1, 0, 2, 4, 4, 5, 6, 3, 4, 12, 0, 0, 3, 1, 5, 5, 6, 3, 4, 11, 1, 0, 4, 2, 1, 5,
        6, 3, 4, 10, 0, 0, 2, 3, 2, 5, 6, 3, 4, 9, 1, 0, 3, 4, 3, 5, 6, 3, 4, 8, 3735928559, 2, 1,
        1, 4294967289, 1056964608, 1073741824, 0, 1, 1, 4, 1, 1, 0, 3, 1, 15, 240, 2, 3, 4, 5, 6,
        7, 1, 2, 0, 1, 3, 28, 45, 10, 0, 0, 0, 0, 0, 3, 45, 4, 1, 1,
    ];

    const GOLDEN_READ11: [u32; 124] = [
        1, 0, 0, 0, 0, 2, 1, 1, 2, 1, 1, 4, 15, 0, 0, 2, 1, 1, 2, 1, 1, 4, 15, 0, 0, 2, 1, 1, 2, 1,
        1, 4, 15, 0, 0, 2, 1, 1, 2, 1, 1, 4, 15, 0, 0, 2, 1, 1, 2, 1, 1, 4, 15, 0, 0, 2, 1, 1, 2,
        1, 1, 4, 15, 0, 0, 2, 1, 1, 2, 1, 1, 4, 15, 0, 0, 2, 1, 1, 2, 1, 1, 4, 15, 4294967295, 3,
        3, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 3, 1, 15, 240, 2, 3, 4, 5, 6, 7, 1, 2, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 1, 0,
    ];

    /// A little-endian word at byte `at`.
    fn put(buf: &mut [u8], at: usize, v: u32) {
        buf[at..at + 4].copy_from_slice(&v.to_le_bytes());
    }

    /// D3D12_BLEND_DESC bytes: both flags on, target `i` with enable `i & 1`,
    /// source `2 + i % 3`, destination `1 + i % 4`, operation `1 + i % 5`,
    /// alpha factors 5 and 6, alpha operation 3, logic operation 4, write
    /// mask `0xf - i`.
    fn blend_bytes() -> Vec<u8> {
        let mut b = vec![0u8; 328];
        put(&mut b, 0, 1);
        put(&mut b, 4, 1);
        for i in 0..8usize {
            let at = 8 + i * 40;
            let n = i as u32;
            put(&mut b, at, n & 1);
            put(&mut b, at + 8, 2 + n % 3);
            put(&mut b, at + 12, 1 + n % 4);
            put(&mut b, at + 16, 1 + n % 5);
            put(&mut b, at + 20, 5);
            put(&mut b, at + 24, 6);
            put(&mut b, at + 28, 3);
            put(&mut b, at + 32, 4);
            b[at + 36] = 0xf - i as u8;
        }
        b
    }

    /// D3D12_RASTERIZER_DESC bytes.
    fn raster_bytes() -> Vec<u8> {
        let mut b = vec![0u8; 44];
        let fields = [
            2,
            1,
            1,
            (-7i32) as u32,
            0.5f32.to_bits(),
            2.0f32.to_bits(),
            0,
            1,
            1,
            4,
            1,
        ];
        for (i, v) in fields.into_iter().enumerate() {
            put(&mut b, i * 4, v);
        }
        b
    }

    /// D3D12_DEPTH_STENCIL_DESC bytes, or with a depth bounds flag the
    /// D3D12_DEPTH_STENCIL_DESC1 ones.
    fn depth_bytes(bounds: Option<u32>) -> Vec<u8> {
        let mut b = vec![0u8; if bounds.is_some() { 56 } else { 52 }];
        for (i, v) in [1, 0, 3, 1].into_iter().enumerate() {
            put(&mut b, i * 4, v);
        }
        b[16] = 0x0f;
        b[17] = 0xf0;
        for (i, v) in [2, 3, 4, 5, 6, 7, 1, 2].into_iter().enumerate() {
            put(&mut b, 20 + i * 4, v);
        }
        if let Some(v) = bounds {
            put(&mut b, 52, v);
        }
        b
    }

    /// D3D12_RT_FORMAT_ARRAY bytes: formats 28, 118 and 10, three targets.
    fn targets_bytes() -> Vec<u8> {
        let mut b = vec![0u8; 36];
        for (i, v) in [28, 118, 10, 0, 0, 0, 0, 0].into_iter().enumerate() {
            put(&mut b, i * 4, v);
        }
        put(&mut b, 32, 3);
        b
    }

    fn identity(f: u32) -> u32 {
        f
    }

    /// The state the old `GraphicsState` test
    /// `graphics_states_round_trip_through_their_words` (victory-gpu
    /// pipeline/host.rs) builds.
    fn rich() -> PsoState {
        let mut g = PsoState::default();
        g.blend.independent = 1;
        g.blend.targets[3].enable = 1;
        g.blend.targets[3].src = 5; // D3D12_BLEND_SRC_ALPHA
        g.blend.targets[3].write_mask = 0x7;
        g.sample_mask = 0xf;
        g.raster.cull_mode = 1; // none
        g.raster.depth_bias = -3;
        g.raster.slope_scaled_depth_bias = 1.5;
        g.depth.stencil_enable = 1;
        g.depth.stencil_read_mask = 0x3c;
        g.depth.back.pass_op = 7; // D3D12_STENCIL_OP_INCR
        g.inputs = ["POSITION", "TEXCOORD"]
            .iter()
            .enumerate()
            .map(|(i, name)| InputElement {
                name: name.as_bytes().to_vec(),
                index: i as u32,
                format: 6, // R32G32B32_FLOAT
                slot: i as u32,
                offset: 0xffff_ffff, // D3D12_APPEND_ALIGNED_ELEMENT
                class: 0,
                step_rate: 0,
            })
            .collect();
        g.strip_cut = 2; // 0xFFFFFFFF
        g.topology = 19; // the console's rectangles
        g.target_count = 2;
        g.target_formats[0] = 10; // R16G16B16A16_FLOAT
        g.target_formats[1] = 24; // R10G10B10A2_UNORM
        g.depth_format = 20; // D32_FLOAT_S8X24_UINT
        g.sample_count = 4;
        g
    }

    /// The words the old `GraphicsState::encode` (victory-gpu, base
    /// 3d2f76b5d) gave, run once on the default state: the pipeline library
    /// keys on them.
    #[test]
    fn vk_cpu_pso_default_state_encodes_as_the_old_words() {
        let g = PsoState::default();
        assert_eq!(g.encode(), GOLDEN_DEFAULT);
        assert_eq!(PsoState::decode(&GOLDEN_DEFAULT), Some(g));
    }

    /// The words the old encode gave for the state of victory-gpu's test
    /// `graphics_states_round_trip_through_their_words` (the golden words
    /// were printed by the old code at base 3d2f76b5d from the same
    /// fields).
    #[test]
    fn vk_cpu_pso_rich_state_encodes_as_the_old_words() {
        let g = rich();
        let words = g.encode();
        assert_eq!(words, GOLDEN_RICH);
        assert_eq!(PsoState::decode(&words), Some(g));
        // Damage is refused, as in the old test.
        assert!(PsoState::decode(&words[..words.len() - 1]).is_none());
        assert!(PsoState::decode(&[words.as_slice(), &[0]].concat()).is_none());
        let mut other = words.clone();
        other[0] = STATE_VERSION + 1;
        assert!(PsoState::decode(&other).is_none());
        assert!(PsoState::decode(&[]).is_none());
    }

    /// The old encode for one per-instance element with an odd-length name
    /// (padded to whole words) and the depth bounds test on (the one extra
    /// trailing word).
    #[test]
    fn vk_cpu_pso_odd_name_and_depth_bounds_encode_as_the_old_words() {
        let mut g = PsoState::default();
        g.inputs = vec![InputElement {
            name: b"COLOR".to_vec(),
            index: 1,
            format: 28,
            slot: 2,
            offset: 12,
            class: 1,
            step_rate: 1,
        }];
        g.depth_bounds = true;
        let words = g.encode();
        assert_eq!(words, GOLDEN_BOUNDS);
        assert_eq!(PsoState::decode(&words), Some(g));
        // A trailing word other than 1 is not a depth bounds flag.
        let mut bad = words.clone();
        *bad.last_mut().unwrap() = 2;
        assert!(PsoState::decode(&bad).is_none());
    }

    /// A stream of the subobject types the state takes, built by hand with
    /// the console's D3D12 layouts, read by the old `GraphicsState::read`
    /// (golden words printed at base 3d2f76b5d) and by [`PsoState::read`].
    #[test]
    fn vk_cpu_pso_reads_a_stream_as_the_old_code_did() {
        let mut g = PsoState::default();
        let subs: [(u32, Vec<u8>); 9] = [
            (8, blend_bytes()),
            (9, 0xdead_beefu32.to_le_bytes().to_vec()),
            (10, raster_bytes()),
            (21, depth_bytes(Some(2))),
            (13, 1u32.to_le_bytes().to_vec()),
            (14, 3u32.to_le_bytes().to_vec()),
            (15, targets_bytes()),
            (16, 118u32.to_le_bytes().to_vec()),
            (17, vec![4, 0, 0, 0, 1, 0, 0, 0]),
        ];
        for (kind, data) in &subs {
            assert_eq!(subobject_len(*kind), Some(data.len()), "kind {kind}");
            g.read(*kind, data, identity);
        }
        assert_eq!(g.encode(), GOLDEN_READ);
        // The 16-bit depth-stencil formats (118) stand in with the PC's.
        assert_eq!(g.target_formats[..3], [28, 45, 10]);
        assert_eq!(g.depth_format, 45);
        assert!(g.depth_bounds, "a flag of 2 is on");
        // The host's mapping of target formats applies to all eight.
        let mut mapped = PsoState::default();
        mapped.read(15, &targets_bytes(), |f| if f == 10 { 28 } else { f });
        assert_eq!(mapped.target_formats[..3], [28, 45, 28]);
        assert_eq!(mapped.target_count, 3);
    }

    /// The same, for the depth-stencil subobject without bounds.
    #[test]
    fn vk_cpu_pso_depth_stencil_subobject_turns_depth_bounds_off() {
        let mut g = PsoState::default();
        g.read(11, &depth_bytes(None), identity);
        assert_eq!(g.encode(), GOLDEN_READ11);
        g.read(21, &depth_bytes(Some(1)), identity);
        assert!(g.depth_bounds);
        g.read(11, &depth_bytes(None), identity);
        assert!(!g.depth_bounds);
        g.read(21, &depth_bytes(Some(0)), identity);
        assert!(!g.depth_bounds);
    }

    /// The old `read` ignored what it does not take; short data (which it
    /// never saw) and the input layout (set through pointers) leave the
    /// state alone here.
    #[test]
    fn vk_cpu_pso_read_leaves_the_state_for_other_subobjects() {
        let mut g = PsoState::default();
        for (kind, len) in [(8, 327), (9, 3), (10, 0), (15, 35), (21, 55)] {
            g.read(kind, &vec![0xff; len], identity);
        }
        g.read(12, &[0xff; 64], identity);
        g.read(0, &[0xff; 64], identity);
        g.read(99, &[0xff; 64], identity);
        assert_eq!(g, PsoState::default());
        assert_eq!(subobject_len(12), None);
        assert_eq!(subobject_len(99), None);
        // Longer data is fine (a stream's subobjects are padded).
        g.read(9, &[1, 0, 0, 0, 0xff, 0xff], identity);
        assert_eq!(g.sample_mask, 1);
    }

    /// The old `read` of the input layout made PC formats of the title's:
    /// 118-120 (16-bit depth-stencil) have no PC format.
    #[test]
    fn vk_cpu_pso_input_elements_take_pc_formats() {
        let mut g = PsoState::default();
        g.set_inputs([118, 28].map(|format| InputElement {
            name: b"X".to_vec(),
            index: 0,
            format,
            slot: 0,
            offset: 0,
            class: 0,
            step_rate: 0,
        }));
        assert_eq!(
            g.inputs.iter().map(|e| e.format).collect::<Vec<_>>(),
            [45, 28]
        );
    }

    /// The old `decode` refused more than 64 elements, names over 256 bytes
    /// or holding NUL, and masks over 255.
    #[test]
    fn vk_cpu_pso_decode_refuses_damaged_records() {
        let g = PsoState::default();
        let words = g.encode();
        // The element count follows the words of blend, rasterizer and depth.
        let count_at = 1 + 2 + 8 * 10 + 1 + 11 + 6 + 8;
        assert_eq!(words[count_at + 1..count_at + 3], [0, 0], "no elements");
        let mut many = words.clone();
        many[count_at] = 65;
        assert!(PsoState::decode(&many).is_none());
        let mut long = words.clone();
        long[count_at] = 1;
        long.insert(count_at + 1, 257);
        assert!(PsoState::decode(&long).is_none());
        // A name with a NUL byte.
        let mut nul = PsoState::default();
        nul.inputs = vec![InputElement {
            name: b"A\0B".to_vec(),
            index: 0,
            format: 0,
            slot: 0,
            offset: 0,
            class: 0,
            step_rate: 0,
        }];
        assert!(PsoState::decode(&nul.encode()).is_none());
        // A write mask past a byte.
        let mut wide = words.clone();
        wide[1 + 2 + 9] = 256;
        assert!(PsoState::decode(&wide).is_none());
        let mut wide = words;
        wide[1 + 2 + 8 * 10 + 1 + 11 + 4] = 256;
        assert!(PsoState::decode(&wide).is_none());
    }
}
