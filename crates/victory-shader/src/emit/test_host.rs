//! The card the translator's compute suites (valu, wave64, compute pairs)
//! run on, behind one interface: D3D12 through [`super::host`] (Windows, as
//! before) or Vulkan through victory-vk's test kit (DXIL -> dxil-spirv), when
//! `VICTORY_SHADER_TEST_BACKEND=vk` and always on Linux (t3's card). The
//! types mirror `host::{Dispatch, Root, View, Stride}` without D3D12 ones, so
//! the suites build on both platforms.
//!
//! Card tests still run only through a GPU lock (`VICTORY_GPU_LOCK=1`:
//! gpu-test.sh here, t3-gpu-test.sh on t3).

use super::HostShader;

/// A typed buffer format: DXGI code (for D3D12) and VkFormat (for Vulkan).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Format {
    pub dxgi: i32,
    pub vk: i32,
}

impl Format {
    pub const R16G16B16A16_UINT: Format = Format { dxgi: 12, vk: 95 };
    pub const R16G16B16A16_FLOAT: Format = Format { dxgi: 10, vk: 97 };
    pub const R16_UINT: Format = Format { dxgi: 57, vk: 74 };
    pub const R32_UINT: Format = Format { dxgi: 42, vk: 98 };
    pub const R32_FLOAT: Format = Format { dxgi: 41, vk: 100 };
    pub const R32G32B32A32_FLOAT: Format = Format { dxgi: 2, vk: 109 };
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

pub enum TestHost {
    #[cfg(windows)]
    D3d(super::host::Host),
    Vk(&'static victory_vk::testkit::Kit),
}

pub enum TestPipeline {
    #[cfg(windows)]
    D3d(
        windows::Win32::Graphics::Direct3D12::ID3D12RootSignature,
        windows::Win32::Graphics::Direct3D12::ID3D12PipelineState,
    ),
    Vk(victory_vk::testkit::Program),
}

/// Placeholder second half of `compute_pipeline`'s pair (the suites destructure `(root, pso)`).
pub struct NoPso;

fn vulkan() -> bool {
    cfg!(not(windows)) || std::env::var("VICTORY_SHADER_TEST_BACKEND").is_ok_and(|v| v == "vk")
}

/// The root layout dxil-spirv translates `s` for: user data, then root views
/// by (slot, kind), as `host::root_signature_for` orders them.
pub fn root_layout(s: &HostShader) -> victory_vk::shader::dxil::RootLayout {
    use victory_vk::shader::dxil::RootViewKind as K;
    let mut views: Vec<(u32, K)> = s
        .root_cbvs
        .iter()
        .map(|&r| (u32::from(r), K::Cbv))
        .chain(s.root_srvs.iter().map(|&r| (u32::from(r), K::Srv)))
        .chain(s.root_uavs.iter().map(|&r| (u32::from(r), K::Uav)))
        .collect();
    views.sort_unstable();
    views.dedup();
    victory_vk::shader::dxil::RootLayout {
        user_data_words: s.user_data_dwords().max(1),
        root_views: views,
        ..Default::default()
    }
}

impl TestHost {
    /// `warp`: D3D12's software adapter (none under Vulkan).
    pub fn new(warp: bool) -> Result<TestHost, String> {
        if vulkan() {
            if warp {
                return Err("no WARP under Vulkan".into());
            }
            return victory_vk::testkit::Kit::shared()
                .map(TestHost::Vk)
                .inspect_err(|e| eprintln!("Vulkan test kit: {e}"));
        }
        #[cfg(windows)]
        {
            super::host::Host::new(warp).map(TestHost::D3d)
        }
        #[cfg(not(windows))]
        unreachable!()
    }

    pub fn compute_pipeline(&self, cs: &HostShader) -> Result<(TestPipeline, NoPso), String> {
        match self {
            #[cfg(windows)]
            TestHost::D3d(h) => h
                .compute_pipeline(cs)
                .map(|(r, p)| (TestPipeline::D3d(r, p), NoPso)),
            TestHost::Vk(k) => k
                .compute(&cs.dxil, &root_layout(cs))
                .map(|p| (TestPipeline::Vk(p), NoPso)),
        }
    }

    pub fn dispatch(
        &self,
        pipe: &TestPipeline,
        _pso: &NoPso,
        d: &Dispatch,
    ) -> Result<Vec<Vec<u32>>, String> {
        match (self, pipe) {
            #[cfg(windows)]
            (TestHost::D3d(h), TestPipeline::D3d(root, pso)) => d3d_dispatch(h, root, pso, d),
            (TestHost::Vk(k), TestPipeline::Vk(p)) => vk_dispatch(k, p, d),
            #[allow(unreachable_patterns)]
            _ => Err("pipeline from another host".into()),
        }
    }
}

fn vk_dispatch(
    k: &victory_vk::testkit::Kit,
    p: &victory_vk::testkit::Program,
    d: &Dispatch,
) -> Result<Vec<Vec<u32>>, String> {
    use victory_vk::testkit::{BufferKind, TestView as V};
    let fmt = |f: Format| ash_format(f.vk);
    let views: Vec<V<'_>> = d
        .views
        .iter()
        .map(|v| {
            Ok(match *v {
                View::Texture(w, h, t) => V::Texture(w, h, t),
                View::RawUav(n) => V::RawUav(n),
                View::RawUavPart(total, view) => V::RawUavPart { total, view },
                View::TextureUav(w, h) => V::TextureUav(w, h),
                View::UintTextureUav(w, h) => V::UintTextureUav(w, h),
                View::HalfUav(n) => V::TypedUav {
                    format: fmt(Format::R16G16B16A16_FLOAT),
                    bytes: 8,
                    elements: n,
                },
                View::HalfUintUav(n) => V::TypedUav {
                    format: fmt(Format::R16G16B16A16_UINT),
                    bytes: 8,
                    elements: n,
                },
                View::Cbv(data) => V::Cbv(data),
                View::Buffer { data, stride } => V::Buffer {
                    data,
                    kind: match stride {
                        Stride::Raw => BufferKind::Raw,
                        Stride::Structured(s) => BufferKind::Structured(s),
                        Stride::Typed => BufferKind::Typed(fmt(Format::R32G32B32A32_FLOAT), 16),
                        Stride::Format(f, b) => BufferKind::Typed(fmt(f), b),
                    },
                },
                View::Cube(..) | View::CubeLevels(..) => {
                    return Err("cube views are not in the Vulkan test kit yet".to_string());
                }
            })
        })
        .collect::<Result<_, _>>()?;
    let mut user = Vec::new();
    let mut root_views = Vec::new();
    for (index, r) in &d.roots {
        match r {
            Root::Constants(c) if *index == 0 => user = c.clone(),
            Root::View { data, .. } => root_views.push(data.clone()),
            Root::Table { .. } => {}
            Root::Constants(_) => return Err(format!("root constants at parameter {index}")),
        }
    }
    k.dispatch(p, &views, &root_views, &user, d.groups)
}

fn ash_format(raw: i32) -> victory_vk::Format {
    victory_vk::Format::from_raw(raw)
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
