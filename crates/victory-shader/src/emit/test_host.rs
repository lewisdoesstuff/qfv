//! The card the translator's compute suites (valu, wave64, compute pairs)
//! run on: D3D12 through [`super::host`] (Windows). They ran on Vulkan too, by
//! way of victory-vk's test kit and dxil-spirv (`VICTORY_SHADER_TEST_BACKEND=vk`,
//! and always on Linux, t3's card); that route went with dxil-spirv (stage 1
//! of the 12-11 cleanup), so `TestHost::new` now says no under Vulkan and the
//! suites skip. Vulkan coverage of the lowered programs is the direct
//! emitter's own suites (`emit_spirv::tests`, and `valu_tests`'
//! `..._on_the_direct_path`), which run the SPIR-V on the test kit.
//!
//! The types mirror `host::{Dispatch, Root, View, Stride}` without D3D12 ones,
//! so the suites build on both platforms.
//!
//! Card tests still run only through a GPU lock (`VICTORY_GPU_LOCK=1`:
//! gpu-test.sh here, t3-gpu-test.sh on t3).
// Off Windows nothing reads what the D3D12 dispatch reads (the suites skip there).
#![cfg_attr(not(windows), allow(dead_code))]

use super::HostShader;

/// A typed buffer format (a DXGI code, for D3D12).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Format {
    pub dxgi: i32,
}

impl Format {
    pub const R16G16B16A16_UINT: Format = Format { dxgi: 12 };
    pub const R16_UINT: Format = Format { dxgi: 57 };
    pub const R32_UINT: Format = Format { dxgi: 42 };
    pub const R32_FLOAT: Format = Format { dxgi: 41 };
}

#[derive(Clone, Copy)]
pub enum Stride {
    Raw,
    Typed,
    Structured(u32),
    Format(Format, u32),
}

/// A view in the heap (see `host::View`).
#[derive(Clone, Copy)]
pub enum View<'a> {
    Texture(u32, u32, &'a [[f32; 4]]),
    Cube(u32, &'a [[f32; 4]]),
    CubeLevels(u32, u32, &'a [[f32; 4]]),
    RawUav(u32),
    RawUavPart(u32, u32),
    TextureUav(u32, u32),
    UintTextureUav(u32, u32),
    HalfUav(u32),
    HalfUintUav(u32),
    Cbv(&'a [u32]),
    Buffer { data: &'a [u32], stride: Stride },
}

pub enum Root {
    Constants(Vec<u32>),
    Table { sampler: bool, index: usize },
    View { srv: bool, data: Vec<u32> },
}

/// A sampler of the sampler heap (none of these suites uses one).
#[derive(Clone, Copy)]
pub struct Sampler;

pub struct Dispatch<'a> {
    pub roots: Vec<(u32, Root)>,
    pub views: &'a [View<'a>],
    pub samplers: &'a [Sampler],
    pub groups: [u32; 3],
}

/// The host the suites run on: D3D12 (Windows). Off Windows there is none
/// (`new` says so, and no value of the type is made).
pub enum TestHost {
    #[cfg(windows)]
    D3d(super::host::Host),
    #[cfg(not(windows))]
    Absent,
}

pub enum TestPipeline {
    #[cfg(windows)]
    D3d(
        windows::Win32::Graphics::Direct3D12::ID3D12RootSignature,
        windows::Win32::Graphics::Direct3D12::ID3D12PipelineState,
    ),
    #[cfg(not(windows))]
    Absent,
}

/// Placeholder second half of `compute_pipeline`'s pair (the suites destructure `(root, pso)`).
pub struct NoPso;

fn vulkan() -> bool {
    cfg!(not(windows)) || std::env::var("VICTORY_SHADER_TEST_BACKEND").is_ok_and(|v| v == "vk")
}

/// The root layout of `s` for the direct emitter's tests: user data, then
/// root views by (slot, kind), as `host::root_signature_for` orders them.
pub fn root_layout(s: &HostShader) -> victory_vk::shader::layout::RootLayout {
    // Unbounded until WP-21 writes the set-2 descriptors (D3).
    victory_vk::shader::layout::RootLayout::for_title(
        &s.root_cbvs,
        &s.root_srvs,
        &s.root_uavs,
        s.user_data_dwords(),
        false,
    )
}

impl TestHost {
    /// `warp`: D3D12's software adapter. `Err` under Vulkan (see the module
    /// doc) and off Windows: the suites then skip.
    pub fn new(warp: bool) -> Result<TestHost, String> {
        if vulkan() {
            let why = "no Vulkan host for the DXIL-lowered suites (dxil-spirv is gone): \
                       the direct emitter's suites cover Vulkan"
                .to_string();
            eprintln!("test host: {why}");
            return Err(why);
        }
        #[cfg(windows)]
        {
            super::host::Host::new(warp).map(TestHost::D3d)
        }
        #[cfg(not(windows))]
        {
            let _ = warp;
            Err("no D3D12 host off Windows".to_string())
        }
    }

    pub fn compute_pipeline(&self, cs: &HostShader) -> Result<(TestPipeline, NoPso), String> {
        #[cfg(windows)]
        {
            let TestHost::D3d(h) = self;
            h.compute_pipeline(cs)
                .map(|(r, p)| (TestPipeline::D3d(r, p), NoPso))
        }
        #[cfg(not(windows))]
        {
            let _ = (self, cs);
            Err("no D3D12 host off Windows".to_string())
        }
    }

    pub fn dispatch(
        &self,
        pipe: &TestPipeline,
        _pso: &NoPso,
        d: &Dispatch,
    ) -> Result<Vec<Vec<u32>>, String> {
        #[cfg(windows)]
        {
            let (TestHost::D3d(h), TestPipeline::D3d(root, pso)) = (self, pipe);
            d3d_dispatch(h, root, pso, d)
        }
        #[cfg(not(windows))]
        {
            let _ = (self, pipe, d);
            Err("no D3D12 host off Windows".to_string())
        }
    }
}

#[cfg(windows)]
fn d3d_dispatch(
    h: &super::host::Host,
    root: &windows::Win32::Graphics::Direct3D12::ID3D12RootSignature,
    pso: &windows::Win32::Graphics::Direct3D12::ID3D12PipelineState,
    d: &Dispatch,
) -> Result<Vec<Vec<u32>>, String> {
    use super::host as h12;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
    let views: Vec<h12::View<'_>> = d
        .views
        .iter()
        .map(|v| match *v {
            View::Texture(w, hh, t) => h12::View::Texture(w, hh, t),
            View::Cube(s, t) => h12::View::Cube(s, t),
            View::CubeLevels(s, l, t) => h12::View::CubeLevels(s, l, t),
            View::RawUav(n) => h12::View::RawUav(n),
            View::RawUavPart(a, b) => h12::View::RawUavPart(a, b),
            View::TextureUav(w, hh) => h12::View::TextureUav(w, hh),
            View::UintTextureUav(w, hh) => h12::View::UintTextureUav(w, hh),
            View::HalfUav(n) => h12::View::HalfUav(n),
            View::HalfUintUav(n) => h12::View::HalfUintUav(n),
            View::Cbv(c) => h12::View::Cbv(c),
            View::Buffer { data, stride } => h12::View::Buffer {
                data,
                stride: match stride {
                    Stride::Raw => h12::Stride::Raw,
                    Stride::Typed => h12::Stride::Typed,
                    Stride::Structured(s) => h12::Stride::Structured(s),
                    Stride::Format(f, b) => h12::Stride::Format(DXGI_FORMAT(f.dxgi), b),
                },
            },
        })
        .collect();
    let roots = d
        .roots
        .iter()
        .map(|(i, r)| {
            (
                *i,
                match r {
                    Root::Constants(c) => h12::Root::Constants(c.clone()),
                    Root::Table { sampler, index } => h12::Root::Table {
                        sampler: *sampler,
                        index: *index,
                    },
                    Root::View { srv, data } => h12::Root::View {
                        srv: *srv,
                        data: data.clone(),
                    },
                },
            )
        })
        .collect();
    h.dispatch(
        root,
        pso,
        &h12::Dispatch {
            roots,
            views: &views,
            samplers: &[],
            groups: d.groups,
        },
    )
}
