//! A stand-in for the indirect diffuse light while rays do not run
//! (Belobug 0603123 and 4f45ab8; `VICTORY_AMBIENT`, off by default).
//!
//! The title's indirect diffuse light comes from probes it fills
//! by tracing rays, which do not run here yet. The program that resolves
//! them (`CS_ScreenProbes_TemporalResolve_*`) then works on inputs nothing
//! wrote: Belobug saw it leave whatever their memory held (bright magenta
//! on translucent surfaces, blocks of colour indoors), and next to nothing
//! where the memory was clear, so that whatever the sun does not reach
//! directly was black. Right after that program, its output (an R9G9B9E5
//! image held as 32-bit integers) is replaced by a constant, or raised to a
//! floor; the title's lighting then applies it with the surfaces' colours.
//! The light in these images does not go with the title's exposure, so the
//! constant is the same in every shot.
//!
//! - `VICTORY_AMBIENT=<level>`: the image is the constant (4f45ab8; 0.6
//!   looked balanced in Belobug's runs).
//! - `VICTORY_AMBIENT=floor:<level>`: pixels darker than the constant are
//!   raised to it (0603123; keeps what the resolve wrote, garbage or not).
//! - unset, `off` or `0`: the title's own output.
//!
//! shortcut: a stopgap, not parity: the same light everywhere, from
//! everywhere. It goes once rays run (`local/fx-rt`).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::s;

use crate::host::{HostList, host};
use crate::object::This;

/// The programs it follows, by the start of their name (the container
/// holds it).
pub(crate) const PROGRAM: &[u8] = b"CS_ScreenProbes_TemporalResolve";
/// Where they write the indirect diffuse light: root parameter and place in
/// its table (dwords).
pub(crate) const LIGHT: (u8, u32) = (1, 176);

/// What the pass does: replace the image by the constant, or raise it to a
/// floor; and the level.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Mode {
    pub(crate) floor: bool,
    pub(crate) level: f32,
}

/// `VICTORY_AMBIENT`'s value as a mode; `None`: off.
fn parse(value: Option<&str>) -> Option<Mode> {
    let value = value?.trim();
    let (floor, level) = match value.strip_prefix("floor:") {
        Some(level) => (true, level),
        None => (false, value),
    };
    let level: f32 = level.trim().parse().ok()?;
    (level.is_finite() && level > 0.0).then_some(Mode { floor, level })
}

/// `level * tint` packed as R9G9B9E5 (the shader's `pack`), for vk's fill.
pub(crate) fn packed(level: f32) -> u32 {
    let c = TINT.map(|t| (t * level).clamp(0.0, 65408.0));
    let most = c.iter().copied().fold(0.0f32, f32::max);
    let mut e = (most.max(1e-9).log2().floor() as i32 + 16).clamp(0, 31);
    let mut scale = (24 - e) as f32;
    if most * scale.exp2() >= 511.5 {
        e = (e + 1).min(31);
        scale = (24 - e) as f32;
    }
    let m = c.map(|x| ((x * scale.exp2() + 0.5) as u32).min(511));
    m[0] | m[1] << 9 | m[2] << 18 | (e as u32) << 27
}

/// The stand-in light's colour (with the level): D3D12's constants.
const TINT: [f32; 3] = [1.0, 0.98, 0.94];

/// The mode, if on.
pub(crate) fn mode() -> Option<Mode> {
    static MODE: OnceLock<Option<Mode>> = OnceLock::new();
    *MODE.get_or_init(|| parse(std::env::var("VICTORY_AMBIENT").ok().as_deref()))
}

const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=5, b0), DescriptorTable(UAV(u0))"
cbuffer Floor : register(b0) { float level; float3 tint; uint floor_only; };
RWTexture2D<uint> light : register(u0);
float3 unpack(uint v) {
    return float3(v & 511, (v >> 9) & 511, (v >> 18) & 511) * exp2(float(v >> 27) - 24.0);
}
uint pack(float3 c) {
    c = clamp(c, 0.0, 65408.0);
    float most = max(c.r, max(c.g, c.b));
    int e = clamp(int(floor(log2(max(most, 1e-9)))) + 16, 0, 31);
    float scale = exp2(float(24 - e));
    if (most * scale >= 511.5) { e = min(e + 1, 31); scale = exp2(float(24 - e)); }
    uint3 m = min(uint3(c * scale + 0.5), 511u);
    return m.r | (m.g << 9) | (m.b << 18) | (uint(e) << 27);
}
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    light.GetDimensions(w, h);
    if (at.x >= w || at.y >= h) return;
    float3 least = tint * level;
    if (floor_only == 0) {
        light[at.xy] = pack(least);
        return;
    }
    float3 c = unpack(light[at.xy]);
    const float3 weights = float3(0.2126, 0.7152, 0.0722);
    float missing = saturate(1.0 - dot(c, weights) / dot(least, weights));
    if (missing > 0.0) light[at.xy] = pack(c + least * missing);
}
"#;

/// Views, used in turn: more than the passes of every list in flight.
const SLOTS: u32 = 1024;

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    views: ID3D12DescriptorHeap,
    step: u32,
    next: AtomicU32,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

fn make(device: &ID3D12Device) -> windows::core::Result<Pass> {
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; out pointers ours.
    let compiled = unsafe {
        D3DCompile(
            SOURCE.as_ptr().cast(),
            SOURCE.len(),
            s!("ambient"),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    let text = |b: &ID3DBlob| {
        // SAFETY: the blob's own bytes.
        unsafe { std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize()) }
            .to_vec()
    };
    if let Err(e) = compiled {
        if let Some(errors) = errors {
            tracing::warn!("ambient light: {}", String::from_utf8_lossy(&text(&errors)));
        }
        return Err(e);
    }
    let code = text(&code.ok_or_else(windows::core::Error::empty)?);
    // SAFETY: the root signature is inside the shader; plain creations.
    unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &code)?;
        let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: code.as_ptr().cast(),
                BytecodeLength: code.len(),
            },
            ..Default::default()
        })?;
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        let views = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: kind,
            NumDescriptors: SLOTS,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        })?;
        Ok(Pass {
            root,
            pso,
            views,
            step: device.GetDescriptorHandleIncrementSize(kind),
            next: AtomicU32::new(0),
        })
    }
}

fn uav_barrier(list: &ID3D12GraphicsCommandList) {
    let barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        ..Default::default()
    };
    // SAFETY: an open list; the barrier names no resource.
    unsafe { list.ResourceBarrier(&[barrier]) };
}

/// Diagnostics: passes recorded since the start.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) static PASSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Writes the stand-in light into `light`, in `list`, after the program
/// that wrote it as an image. Whether it recorded anything (the list's
/// pipeline, root signature and heaps are then ours).
pub(crate) fn apply(list: &HostList, light: This) -> bool {
    let (Some(mode), Some(host)) = (mode(), host()) else {
        return false;
    };
    let Some(light) = crate::resource::host_resource(light) else {
        return false;
    };
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    let Some(pass) = PASS
        .get_or_init(|| {
            make(&host.device)
                .inspect_err(|e| tracing::warn!(error = %e, "no ambient light"))
                .ok()
        })
        .as_ref()
    else {
        return false;
    };
    // SAFETY: a live resource.
    let d = unsafe { light.GetDesc() };
    static ONCE: std::sync::Once = std::sync::Once::new();
    if d.Format != DXGI_FORMAT_R32_UINT || d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D {
        ONCE.call_once(|| {
            tracing::warn!(
                format = d.Format.0,
                "no ambient light: another kind of image"
            )
        });
        return false;
    }
    ONCE.call_once(|| {
        tracing::info!(
            level = mode.level,
            floor = mode.floor,
            width = d.Width,
            height = d.Height,
            "ambient light (VICTORY_AMBIENT): the probes' indirect diffuse light is a constant"
        );
    });
    let slot = pass.next.fetch_add(1, Ordering::Relaxed) % SLOTS;
    list.keep(light);
    let l = &list.list;
    uav_barrier(l);
    // SAFETY: an open list; a live texture the list keeps, in the
    // unordered-access state as the program before left it; a view in a slot
    // no list in flight reads.
    unsafe {
        let cpu = pass.views.GetCPUDescriptorHandleForHeapStart();
        let gpu = pass.views.GetGPUDescriptorHandleForHeapStart();
        let at = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: cpu.ptr + (slot * pass.step) as usize,
        };
        let view = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        host.device
            .CreateUnorderedAccessView(light, None::<&ID3D12Resource>, Some(&view), at);
        l.SetDescriptorHeaps(&[Some(pass.views.clone())]);
        l.SetComputeRootSignature(&pass.root);
        l.SetPipelineState(&pass.pso);
        let constants: [u32; 5] = [
            mode.level.to_bits(),
            1.0f32.to_bits(),
            0.98f32.to_bits(),
            0.94f32.to_bits(),
            u32::from(mode.floor),
        ];
        l.SetComputeRoot32BitConstants(0, 5, constants.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(
            1,
            D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: gpu.ptr + u64::from(slot * pass.step),
            },
        );
        l.Dispatch((d.Width as u32).div_ceil(8), d.Height.div_ceil(8), 1);
    }
    uav_barrier(l);
    PASSES.fetch_add(1, Ordering::Relaxed);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// vk's fill value unpacks (as the title reads R9G9B9E5) to the tinted level.
    #[test]
    fn vk_cpu_the_packed_light_unpacks_to_the_tinted_level() {
        for level in [0.6f32, 0.05, 3.0] {
            let v = packed(level);
            let e = (v >> 27) as f32 - 24.0;
            let got = [v & 511, (v >> 9) & 511, (v >> 18) & 511].map(|m| m as f32 * e.exp2());
            for (g, t) in got.iter().zip(TINT) {
                let want = t * level;
                assert!((g - want).abs() <= want * 0.01, "{level}: {got:?}");
            }
        }
    }

    /// Off unless a level above 0 is given; `floor:` picks the floor.
    #[test]
    fn the_switch_reads_a_level_and_a_mode() {
        for off in [
            None,
            Some(""),
            Some("off"),
            Some("0"),
            Some("-1"),
            Some("nan"),
        ] {
            assert_eq!(parse(off), None, "{off:?}");
        }
        assert_eq!(
            parse(Some("0.6")),
            Some(Mode {
                floor: false,
                level: 0.6
            })
        );
        assert_eq!(
            parse(Some(" floor:0.25 ")),
            Some(Mode {
                floor: true,
                level: 0.25
            })
        );
    }

    /// The pass compiles with the system's compiler and the host takes it.
    #[test]
    fn gpu_ambient_pass_builds() {
        let Some(host) = crate::host::host() else {
            return;
        };
        make(&host.device).expect("the ambient pass");
    }
}
