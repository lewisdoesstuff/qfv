//! Format casting on this card (card plan #2, GPU agent 12-01): the title
//! writes a texture as `R32_UINT` and reads it through a view placed over the
//! same memory as `R9G9B9E5_SHAREDEXP` (run 999: 91 such reads a frame, each
//! two copies through a buffer, `texture.rs` `alias`). With relaxed format
//! casting the host texture can carry `R9G9B9E5_SHAREDEXP` in its castable
//! formats and be read through a view of that format directly. This checks
//! that the runtime and driver allow it, that legacy barriers work on such a
//! texture (all of ours are legacy), and that the read decodes the texels as
//! the console would. GPU test: one at a time, with a timeout (`AGENTS.md`);
//! skipped without a hardware device.

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT_R9G9B9E5_SHAREDEXP, DXGI_FORMAT_R32_UINT, DXGI_SAMPLE_DESC,
};
use windows::core::Interface;

use crate::card_compare_tests::Gpu;

const PROBE: &str = r#"
#define RS "DescriptorTable(SRV(t0)), UAV(u0)"
Texture2D<float4> t : register(t0);
RWByteAddressBuffer o : register(u0);
[RootSignature(RS)]
[numthreads(16, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    float4 v = t.Load(int3(id.x, 0, 0));
    o.Store3(id.x * 12, asuint(v.xyz));
}
"#;

/// A shared-exponent texel: 9-bit mantissas and a 5-bit exponent (bias 15),
/// each channel `mantissa * 2^(exponent - 15 - 9)`.
fn rgb9e5(r: u32, g: u32, b: u32, exponent: u32) -> (u32, [f32; 3]) {
    let scale = 2f32.powi(exponent as i32 - 24);
    (
        r | g << 9 | b << 18 | exponent << 27,
        [r as f32 * scale, g as f32 * scale, b as f32 * scale],
    )
}

#[test]
fn gpu_a_uint_texture_reads_as_shared_exponent_through_a_cast_view() {
    probe(D3D12_BARRIER_LAYOUT_COMMON, D3D12_RESOURCE_STATE_COMMON);
}

/// As above, made in the layout of the legacy state it starts in (unordered
/// access: the title's packed-light textures are written by compute), then
/// moved with legacy barriers from that state.
#[test]
fn gpu_a_cast_texture_made_in_a_legacy_state_layout_takes_legacy_barriers() {
    probe(
        D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    );
}

/// The texture made in `layout`, the legacy state it is then in being
/// `state`.
fn probe(layout: D3D12_BARRIER_LAYOUT, state: D3D12_RESOURCE_STATES) {
    let Some(mut gpu) = Gpu::new() else {
        return;
    };
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
    // SAFETY: a plain query into a struct of the size given.
    let asked = unsafe {
        gpu.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS12,
            (&raw mut options).cast(),
            std::mem::size_of_val(&options) as u32,
        )
    };
    let device10 = gpu.device.cast::<ID3D12Device10>().ok();
    eprintln!(
        "cast probe: OPTIONS12 {}; RelaxedFormatCastingSupported {}, EnhancedBarriersSupported {}, ID3D12Device10 {}",
        if asked.is_ok() {
            "answered"
        } else {
            "not answered"
        },
        options.RelaxedFormatCastingSupported.as_bool(),
        options.EnhancedBarriersSupported.as_bool(),
        device10.is_some(),
    );
    let (Ok(()), true, Some(device10)) = (
        asked,
        options.RelaxedFormatCastingSupported.as_bool(),
        device10,
    ) else {
        eprintln!("cast probe: not available here; the plan's item 2 falls back (card-plan §3)");
        return;
    };

    const N: u32 = 16;
    let texels: Vec<(u32, [f32; 3])> = (0..N)
        .map(|i| rgb9e5(256 + i, 128 + 3 * i, 511 - 7 * i, 10 + i % 12))
        .collect();

    // The host texture as the title makes it (written as R32_UINT, by
    // shaders too), with the read format castable.
    let desc = D3D12_RESOURCE_DESC1 {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(N),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R32_UINT,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let castable = [DXGI_FORMAT_R9G9B9E5_SHAREDEXP];
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: descriptions of our own; the out pointer is ours.
    unsafe {
        device10
            .CreateCommittedResource3(
                &D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_DEFAULT,
                    ..Default::default()
                },
                D3D12_HEAP_FLAG_NONE,
                &desc,
                layout,
                None,
                None::<&ID3D12ProtectedResourceSession>,
                Some(&castable),
                &mut texture,
            )
            .expect("a texture with a castable format");
    }
    let texture = texture.unwrap();

    // Its texels, uploaded with legacy barriers (as all of ours are).
    let upload = gpu.buffer(D3D12_HEAP_TYPE_UPLOAD, 256);
    let out = gpu.buffer(D3D12_HEAP_TYPE_DEFAULT, u64::from(N) * 12);
    let back = gpu.buffer(D3D12_HEAP_TYPE_READBACK, u64::from(N) * 12);
    // SAFETY: the upload buffer's own mapping, 256 bytes.
    unsafe {
        let mut p = std::ptr::null_mut();
        upload.Map(0, None, Some(&mut p)).unwrap();
        for (i, (bits, _)) in texels.iter().enumerate() {
            *(p as *mut u32).add(i) = *bits;
        }
    }

    // The read: a view of the cast format, in a shader-visible heap.
    // SAFETY: descriptions of our own.
    let heap: ID3D12DescriptorHeap = unsafe {
        gpu.device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .unwrap()
    };
    // SAFETY: a live texture and our heap's first slot.
    unsafe {
        gpu.device.CreateShaderResourceView(
            &texture,
            Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV {
                        MipLevels: 1,
                        ..Default::default()
                    },
                },
            }),
            heap.GetCPUDescriptorHandleForHeapStart(),
        );
    }

    let mut code: Option<ID3DBlob> = None;
    // SAFETY: the source lives through the call; the blob's own bytes.
    let (root, pso) = unsafe {
        D3DCompile(
            PROBE.as_ptr().cast(),
            PROBE.len(),
            windows::core::s!("cast probe"),
            None,
            None,
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
            0,
            0,
            &mut code,
            None,
        )
        .expect("the probe compiles");
        let code = code.unwrap();
        let bytes =
            std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
        let root: ID3D12RootSignature = gpu.device.CreateRootSignature(0, bytes).unwrap();
        let pso: ID3D12PipelineState = gpu
            .device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.GetBufferPointer(),
                    BytecodeLength: code.GetBufferSize(),
                },
                ..Default::default()
            })
            .unwrap();
        (root, pso)
    };

    let move_to = |list: &ID3D12GraphicsCommandList,
                   r: &ID3D12Resource,
                   from: D3D12_RESOURCE_STATES,
                   to: D3D12_RESOURCE_STATES| unsafe {
        list.ResourceBarrier(&[crate::host::transition(r, from, to)]);
    };
    gpu.run(|list| {
        // SAFETY: an open list of the test's, live resources and states as
        // moved here.
        unsafe {
            move_to(list, &texture, state, D3D12_RESOURCE_STATE_COPY_DEST);
            list.CopyTextureRegion(
                &D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&texture),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        SubresourceIndex: 0,
                    },
                },
                0,
                0,
                0,
                &D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&upload),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_R32_UINT,
                                Width: N,
                                Height: 1,
                                Depth: 1,
                                RowPitch: 256,
                            },
                        },
                    },
                },
                None,
            );
            move_to(
                list,
                &texture,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            );
            move_to(
                list,
                &out,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            );
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            list.SetDescriptorHeaps(&[Some(heap.clone())]);
            list.SetComputeRootDescriptorTable(0, heap.GetGPUDescriptorHandleForHeapStart());
            list.SetComputeRootUnorderedAccessView(1, out.GetGPUVirtualAddress());
            list.Dispatch(1, 1, 1);
            move_to(
                list,
                &out,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            );
            list.CopyBufferRegion(&back, 0, &out, 0, u64::from(N) * 12);
        }
    });
    // SAFETY: a plain query.
    let removed = unsafe { gpu.device.GetDeviceRemovedReason() };
    assert!(removed.is_ok(), "the device was removed: {removed:?}");
    // SAFETY: the read-back buffer's own mapping, after the run was waited for.
    let got: Vec<[f32; 3]> = unsafe {
        let mut p = std::ptr::null_mut();
        back.Map(0, None, Some(&mut p)).unwrap();
        (0..N as usize)
            .map(|i| std::array::from_fn(|c| *(p as *const f32).add(i * 3 + c)))
            .collect()
    };
    for (i, ((bits, want), got)) in texels.iter().zip(&got).enumerate() {
        assert_eq!(got, want, "texel {i} (bits {bits:#010x})");
    }
    eprintln!("cast probe: {N} texels written as R32_UINT read back as R9G9B9E5 exactly");
}
