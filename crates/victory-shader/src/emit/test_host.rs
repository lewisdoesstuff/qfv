//! The card the translator's suites run on: Vulkan, through victory-vk's test kit.
//!
//! A suite lowers a program as the translator does and keeps its [`HostShader`]. The host finds
//! the module that program was written from ([`module`]: `Shader::finish` leaves each one here,
//! in tests only), has the direct emitter write its SPIR-V, as the game's backend does, and
//! runs that. What the kit has no way to run (samplers, cubes, draws) is in [`vulkan`], and ray
//! queries in [`rays`], draws with pixels left out in [`masked`].
//!
//! Card tests run only through a GPU lock (`VICTORY_GPU_LOCK=1`), one at a time: a [`Host`] is
//! a turn on the card.

mod masked;
mod rays;
mod vulkan;

pub use rays::Triangles;

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard};

use victory_vk::Format;
use victory_vk::shader::layout::{RootLayout, RootViewKind};
use victory_vk::shader::reflect::reflect;
use victory_vk::testkit::{BufferKind, Kit, Program, TestView};

use super::bitcode::{Attr, Const, Op, Term, V};
use super::container::SigElement;
use super::shader::Shader;
use super::{HostShader, lower};
use crate::emit_spirv::{SpirvLayout, SpirvRootViewKind, options};
use crate::native::HwStage;

/// A module as `Shader::finish` got it, and the [`lower::host_float`] forms it was lowered with
/// (the emitter declares the float controls they need).
type Finished = (Shader, u32);

thread_local! {
    /// The modules this test's thread finished, by the hash of the DXIL written from each.
    static MODULES: RefCell<HashMap<[u8; 32], Finished>> = RefCell::new(HashMap::new());
}

/// `Shader::finish` wrote `dxil` from `module`.
pub(super) fn remember(module: Shader, dxil: &[u8]) {
    let module = (module, lower::host_float());
    MODULES.with_borrow_mut(|m| m.insert(*blake3::hash(dxil).as_bytes(), module));
}

/// The module `shader` was written from, on this thread.
fn finished(shader: &HostShader) -> Finished {
    let name = *blake3::hash(&shader.dxil).as_bytes();
    MODULES
        .with_borrow(|m| m.get(&name).cloned())
        .expect("a program this thread lowered")
}

fn module(shader: &HostShader) -> Shader {
    finished(shader).0
}

/// `module` as a program that binds nothing.
pub fn bare(stage: HwStage, module: Shader) -> HostShader {
    HostShader {
        stage,
        dxil: module.finish(),
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        record_srvs: Vec::new(),
        half_views: Vec::new(),
    }
}

/// A pixel shader that writes ones.
pub fn white() -> HostShader {
    let mut s = Shader::new(true);
    s.outputs = vec![SigElement {
        name: "SV_Target".into(),
        index: 0,
        kind: 16,
        comp: 9,
        interp: 0,
        row: Some(0),
        col: 0,
        cols: 4,
        usage: 15,
        half: false,
    }];
    for col in 0..4 {
        let one = s.m.f32(1f32.to_bits());
        let args = [s.m.i32(0), s.m.i32(0), s.m.i8(col), one];
        let (b, void) = (s.entry, s.t.void);
        s.op(b, "storeOutput.f32", Attr::NoUnwind, void, 5, &args);
    }
    s.m.terminate(s.entry, Term::Ret);
    bare(HwStage::Ps, s)
}

/// The root layout of `s`: user data, then root views by (slot, kind).
pub fn root_layout(s: &HostShader) -> RootLayout {
    // (root views by address: the kit writes no set-2 descriptors)
    let mut root = RootLayout::for_title(
        &s.root_cbvs,
        &s.root_srvs,
        &s.root_uavs,
        s.user_data_dwords(),
        false,
    );
    root.static_samplers = (0..s.samplers.len() as u32).map(|i| (i, i)).collect();
    root
}

/// `root` as the direct emitter takes it.
pub fn spirv_layout(root: &RootLayout) -> SpirvLayout {
    let kind = |k| match k {
        RootViewKind::Cbv => SpirvRootViewKind::Cbv,
        RootViewKind::Srv => SpirvRootViewKind::Srv,
        RootViewKind::Uav => SpirvRootViewKind::Uav,
    };
    SpirvLayout {
        user_data_words: root.user_data_words,
        root_views: root.root_views.iter().map(|&(r, k)| (r, kind(k))).collect(),
        push_base: root.push_base,
        static_samplers: root.static_samplers.clone(),
        bounded: root.bounded,
        ..SpirvLayout::default()
    }
}

/// `shader`'s SPIR-V over `root`, structurally valid, and the wave size it asks for (0: any).
pub fn spirv(shader: &HostShader, root: &RootLayout) -> Result<(Vec<u32>, u32), String> {
    let (mut module, forms) = finished(shader);
    module.clean_up();
    let was = lower::TEST_HOST_FLOAT.replace(Some(forms));
    let words = crate::emit_spirv::emit_shader(&mut module, &spirv_layout(root));
    lower::TEST_HOST_FLOAT.set(was);
    let words = words?;
    crate::emit_spirv::tests::validate_spirv_structure(&words)?;
    Ok((words, module.wave_size.unwrap_or(0)))
}

/// Whether the direct emitter writes valid SPIR-V for `shader`.
pub fn valid_spirv(shader: &HostShader) -> Result<(), String> {
    spirv(shader, &root_layout(shader)).map(|_| ())
}

/// Fails unless [`valid_spirv`].
pub fn check_spirv(shader: &HostShader) {
    valid_spirv(shader).unwrap_or_else(|e| panic!("SPIR-V: {e}"));
}

/// An operand of a call ([`calls`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operand {
    Int(u32),
    Undef,
    /// A float constant or a value the program computes.
    Other,
}

/// The `dx.op` calls of `shader` whose name starts with `op`, in the order written: of each, its
/// operands, the opcode first.
pub fn calls(shader: &HostShader, op: &str) -> Vec<Vec<Operand>> {
    let m = module(shader).m;
    let op = format!("dx.op.{op}");
    let operand = |v: &V| match *v {
        V::Const(i) => match m.consts[i as usize].1 {
            Const::Int(n) => Operand::Int(n as u32),
            Const::Undef => Operand::Undef,
            _ => Operand::Other,
        },
        _ => Operand::Other,
    };
    m.blocks
        .iter()
        .flat_map(|b| &b.body)
        .filter_map(|&i| match &m.insts[i as usize].op {
            Op::Call(f, args) if m.funcs[*f as usize].name.starts_with(&op) => {
                Some(args.iter().map(operand).collect())
            }
            _ => None,
        })
        .collect()
}

/// Operand `k` of each call of `op` ([`calls`]), an integer constant, in rising order.
pub fn constants(shader: &HostShader, op: &str, k: usize) -> Vec<u32> {
    let mut all: Vec<u32> = calls(shader, op)
        .iter()
        .map(|args| match args[k] {
            Operand::Int(n) => n,
            other => panic!("{op}: operand {k} is {other:?}"),
        })
        .collect();
    all.sort_unstable();
    all
}

/// How a read-only buffer is viewed.
#[derive(Clone, Copy)]
pub enum Stride {
    Raw,
    /// Structured, elements of this many bytes.
    Structured(u32),
    /// Typed, elements in this format of this many bytes.
    Format(Format, u32),
}

/// A view in the heap.
#[derive(Clone, Copy)]
pub enum View<'a> {
    /// An RGBA32F texture (width, height, texels row by row).
    Texture(u32, u32, &'a [[f32; 4]]),
    /// An RGBA32F texture with mips (width, height, levels, texels level by level, largest first).
    TextureLevels(u32, u32, u32, &'a [[f32; 4]]),
    /// An RGBA32F cube with mips (face size, levels, texels face by face, +x -x +y -y +z -z,
    /// each face's levels largest first).
    CubeLevels(u32, u32, &'a [[f32; 4]]),
    /// A raw buffer UAV of this many dwords, zeroed.
    RawUav(u32),
    /// A raw buffer of this many dwords, zeroed, under a UAV of its first so many: the whole
    /// buffer is read back.
    RawUavPart(u32, u32),
    /// A typed R16G16B16A16_UINT buffer UAV of this many elements, zeroed: what a program that
    /// moves halves is shown for an RGBA16F one ([`HostShader::half_views`]).
    HalfUintUav(u32),
    /// A constant buffer of these dwords.
    Cbv(&'a [u32]),
    Buffer {
        data: &'a [u32],
        stride: Stride,
    },
}

impl<'a> View<'a> {
    /// As the kit has it; `None`: a view only [`vulkan`] makes.
    fn kits(self) -> Option<TestView<'a>> {
        Some(match self {
            View::Texture(w, h, texels) => TestView::Texture(w, h, texels),
            View::CubeLevels(..) | View::TextureLevels(..) => return None,
            View::RawUav(n) => TestView::RawUav(n),
            View::RawUavPart(total, view) => TestView::RawUavPart { total, view },
            View::HalfUintUav(elements) => TestView::TypedUav {
                format: Format::R16G16B16A16_UINT,
                bytes: 8,
                elements,
            },
            View::Cbv(data) => TestView::Cbv(data),
            View::Buffer { data, stride } => TestView::Buffer {
                data,
                kind: match stride {
                    Stride::Raw => BufferKind::Raw,
                    Stride::Structured(n) => BufferKind::Structured(n),
                    Stride::Format(f, bytes) => BufferKind::Typed(f, bytes),
                },
            },
        })
    }
}

/// A sampler of the sampler heap, clamping: how it filters.
#[derive(Clone, Copy)]
pub enum Sampler {
    Point,
    /// Points of a level, linear between levels.
    LinearMips,
}

/// One dispatch.
pub struct Dispatch<'a> {
    /// The user-data dwords (those past its end are 0).
    pub user_data: &'a [u32],
    /// What each root view holds, in [`root_layout`]'s order.
    pub root_views: &'a [Vec<u32>],
    /// The view heap, in order.
    pub views: &'a [View<'a>],
    /// The sampler heap, in order.
    pub samplers: &'a [Sampler],
    pub groups: [u32; 3],
}

impl Default for Dispatch<'_> {
    fn default() -> Self {
        Dispatch {
            user_data: &[],
            root_views: &[],
            views: &[],
            samplers: &[],
            groups: [1, 1, 1],
        }
    }
}

/// What [`Host::draw`] draws into an RGBA32F target, cleared to 0.
pub enum Draw<'a> {
    /// A triangle: three vertices, tightly packed in the vertex shader's input order.
    Triangle(&'a [f32]),
    /// This many mesh thread groups.
    MeshGroups(u32),
}

/// A compute program on the card.
pub enum Compute {
    Kit(Box<Program>),
    /// One with a sampler heap.
    Sampled(vulkan::Sampled),
}

/// A turn on the card.
pub struct Host {
    kit: &'static Kit,
    _turn: MutexGuard<'static, ()>,
}

static TURN: Mutex<()> = Mutex::new(());

impl Host {
    /// `None` without the GPU lock: the test is skipped, and says so.
    pub fn new() -> Option<Host> {
        let turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
        Some(Host {
            kit: Kit::for_test()?,
            _turn: turn,
        })
    }

    fn program(&self, cs: &HostShader) -> Result<Compute, String> {
        let root = root_layout(cs);
        let (words, wave) = spirv(cs, &root)?;
        let sampler_heap = (crate::emit_spirv::SAMPLER_HEAP_SET, 0);
        let program = if reflect(&words)?.bindings.contains_key(&sampler_heap) {
            Compute::Sampled(vulkan::Sampled::new(&self.kit.dev, &words, &root)?)
        } else {
            Compute::Kit(Box::new(self.kit.compute_waved(&words, &root, wave)?))
        };
        self.kit.vvl_check()?;
        Ok(program)
    }

    pub fn compute_pipeline(&self, cs: &HostShader) -> Compute {
        self.program(cs).unwrap_or_else(|e| panic!("{e}"))
    }

    /// [`Host::compute_pipeline`] of a program that asks for a wave size: `None` (and a line)
    /// on a card without waves of it.
    pub fn waved_pipeline(&self, cs: &HostShader) -> Option<Compute> {
        match self.program(cs) {
            Err(e) if e.starts_with("the program needs a wave of") => {
                eprintln!("{e}: not run");
                None
            }
            program => Some(program.unwrap_or_else(|e| panic!("{e}"))),
        }
    }

    /// Runs `cs` and returns each UAV's contents in heap order.
    pub fn dispatch(&self, cs: &Compute, d: &Dispatch) -> Vec<Vec<u32>> {
        let out = match cs {
            Compute::Kit(program) => {
                let views: Option<Vec<_>> = d.views.iter().map(|v| v.kits()).collect();
                let views = views.expect("no cube in a program without samplers");
                self.kit
                    .dispatch(program, &views, d.root_views, d.user_data, d.groups)
            }
            Compute::Sampled(program) => program.dispatch(d),
        };
        let out = out.unwrap_or_else(|e| panic!("dispatch: {e}"));
        self.checked();
        out
    }

    /// [`Host::dispatch`] of one group without root views or samplers.
    pub fn run(&self, cs: &Compute, user_data: &[u32], views: &[View]) -> Vec<Vec<u32>> {
        self.dispatch(
            cs,
            &Dispatch {
                user_data,
                views,
                ..Default::default()
            },
        )
    }

    /// Draws with pixels of each quad left out: see [`masked::draw`].
    pub fn draw_masked(
        &self,
        front: &[&HostShader],
        pixels: u32,
        behind: &[&HostShader],
        size: u32,
    ) -> Vec<[f32; 4]> {
        let texels = masked::draw(&self.kit.dev, front, pixels, behind, size);
        let texels = texels.unwrap_or_else(|e| panic!("draw: {e}"));
        self.checked();
        texels
    }

    /// Runs a compute program with a ray query: see [`rays::trace`].
    pub fn trace(
        &self,
        cs: &HostShader,
        there: Triangles,
        rays: &[u32],
        words: usize,
    ) -> Option<Vec<u32>> {
        let out = rays::trace(&self.kit.dev, cs, there, rays, words);
        let out = out.unwrap_or_else(|e| panic!("trace: {e}"));
        self.checked();
        out
    }

    /// The float controls the card has, as the backend tells the emitter
    /// ([`options::set_float_controls`]).
    pub fn float_controls(&self) -> u32 {
        let mut v12 = ash::vk::PhysicalDeviceVulkan12Properties::default();
        let mut query = ash::vk::PhysicalDeviceProperties2::default().push_next(&mut v12);
        let dev = &self.kit.dev;
        // SAFETY: a plain query.
        unsafe {
            dev.instance
                .get_physical_device_properties2(dev.pdev, &mut query)
        };
        let apart =
            v12.denorm_behavior_independence != ash::vk::ShaderFloatControlsIndependence::NONE;
        let preserve = v12.shader_signed_zero_inf_nan_preserve_float32 != 0;
        let flush = v12.shader_denorm_flush_to_zero_float32 != 0 && apart;
        (if preserve { options::PRESERVE_F32 } else { 0 })
            | if flush { options::FTZ_F32 } else { 0 }
    }

    fn checked(&self) {
        self.kit.vvl_check().unwrap_or_else(|e| panic!("{e}"));
    }

    /// Draws with the shaders of `stages` (in pipeline order, the pixel shader last; their user
    /// data 0) into a target of `size` and returns its texels.
    pub fn draw(&self, stages: &[&HostShader], d: &Draw, size: (u32, u32)) -> Vec<[f32; 4]> {
        let texels = vulkan::draw(&self.kit.dev, stages, d, size);
        let texels = texels.unwrap_or_else(|e| panic!("draw: {e}"));
        self.checked();
        texels
    }
}
