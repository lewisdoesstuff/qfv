//! Review3 step 4, slice A's open hazard (ignored; GPU, one at a time through gpu-test.sh):
//! a view's host slot written from null to real (and back) while a submission already on the
//! card reads it. A long dispatch reads a buffer slot and a texture slot of a shader-visible
//! heap over and over (the slot index not provably constant, so its descriptor is fetched
//! anew each time) and counts what it saw: zero (the null view), the expected value (the real
//! view), or anything else (a torn or garbage descriptor). Meanwhile the CPU rewrites both
//! slots, real and null in turn, as fast as it can until the card is done. Passes when the
//! device lives and nothing else was read.

use crate::card_compare_tests::Gpu;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

const EXPECT: u32 = 0x1234_5678;

const SHADER: &str = r#"
#define RS "DescriptorTable(UAV(u0), SRV(t0, space=1, numDescriptors=8), SRV(t0, space=2, numDescriptors=8)), RootConstants(num32BitConstants=2, b0)"
cbuffer C : register(b0) { uint loops; uint expect; };
RWByteAddressBuffer outp : register(u0);
Buffer<uint> bufs[8] : register(t0, space1);
Texture2D<uint> texs[8] : register(t0, space2);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint nb0 = 0, nb1 = 0, nb2 = 0, nt0 = 0, nt1 = 0, nt2 = 0;
    for (uint i = 0; i < loops; i++) {
        uint s = (i >> 24) & 7;
        uint b = bufs[s].Load((id.x + i) & 1023);
        uint t = texs[s].Load(int3((id.x + i) & 63, (i >> 6) & 63, 0));
        if (b == 0) nb0++; else if (b == expect) nb1++; else nb2++;
        if (t == 0) nt0++; else if (t == expect) nt1++; else nt2++;
    }
    // Null and real in units of 256 (the totals reach 2^32); the rest exact.
    outp.InterlockedAdd(0, nb0 >> 8); outp.InterlockedAdd(4, nb1 >> 8); outp.InterlockedAdd(8, nb2);
    outp.InterlockedAdd(12, nt0 >> 8); outp.InterlockedAdd(16, nt1 >> 8); outp.InterlockedAdd(20, nt2);
}
"#;

fn one(mut gpu: Gpu, label: &str, groups: u32, loops: u32) {
    let device = gpu.device.clone();
    let code = crate::host::compile(
        SHADER,
        windows::core::s!("main"),
        windows::core::s!("cs_5_1"),
    )
    .expect("the test's shader");
    // SAFETY: plain D3D12 object creation and use; every resource outlives the
    // runs that read it (waited for below).
    unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &code).unwrap();
        let pso: ID3D12PipelineState = device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.as_ptr().cast(),
                    BytecodeLength: code.len(),
                },
                ..Default::default()
            })
            .unwrap();
        // The real views' data: a 1024-element buffer and a 64x64 texture, all EXPECT.
        let upload = Gpu::buffer_on(&device, D3D12_HEAP_TYPE_UPLOAD, 4096 + 64 * 256);
        let mut p = std::ptr::null_mut();
        upload.Map(0, None, Some(&mut p)).unwrap();
        std::slice::from_raw_parts_mut(p.cast::<u32>(), (4096 + 64 * 256) / 4).fill(EXPECT);
        upload.Unmap(0, None);
        let buffer = Gpu::buffer_on(&device, D3D12_HEAP_TYPE_DEFAULT, 4096);
        let mut texture: Option<ID3D12Resource> = None;
        device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_DEFAULT,
                    ..Default::default()
                },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: 64,
                    Height: 64,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_R32_UINT,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut texture,
            )
            .unwrap();
        let texture = texture.unwrap();
        let out = Gpu::buffer_on(&device, D3D12_HEAP_TYPE_DEFAULT, 256);
        let back = Gpu::buffer_on(&device, D3D12_HEAP_TYPE_READBACK, 256);
        gpu.run(|list| {
            list.CopyBufferRegion(&buffer, 0, &upload, 0, 4096);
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
                            Offset: 4096,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_R32_UINT,
                                Width: 64,
                                Height: 64,
                                Depth: 1,
                                RowPitch: 256,
                            },
                        },
                    },
                },
                None,
            );
            let barrier = |r: &ID3D12Resource, before, after| D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: std::mem::transmute_copy(r),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: before,
                        StateAfter: after,
                    }),
                },
                ..Default::default()
            };
            list.ResourceBarrier(&[
                barrier(
                    &texture,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                ),
                barrier(
                    &buffer,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                ),
            ]);
        });
        // The shader-visible heap: the UAV at 0, buffers at 1-8, textures at 9-16.
        let heap: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 17,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .unwrap();
        let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
            as usize;
        let cpu = heap.GetCPUDescriptorHandleForHeapStart();
        let at = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: cpu.ptr + i * step,
        };
        device.CreateUnorderedAccessView(
            &out,
            None,
            Some(&D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        FirstElement: 0,
                        NumElements: 64,
                        Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                        ..Default::default()
                    },
                },
            }),
            at(0),
        );
        let buffer_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: 0,
                    NumElements: 1024,
                    ..Default::default()
                },
            },
        };
        let texture_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MipLevels: 1,
                    ..Default::default()
                },
            },
        };
        let set = |real: bool| {
            let (b, t) = if real {
                (Some(&buffer), Some(&texture))
            } else {
                (None, None)
            };
            for i in 1..=8 {
                device.CreateShaderResourceView(b, Some(&buffer_desc), at(i));
                device.CreateShaderResourceView(t, Some(&texture_desc), at(8 + i));
            }
        };
        set(false);
        let t0 = std::time::Instant::now();
        let value = gpu.start(|list| {
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            list.SetDescriptorHeaps(&[Some(heap.clone())]);
            list.SetComputeRootDescriptorTable(0, heap.GetGPUDescriptorHandleForHeapStart());
            list.SetComputeRoot32BitConstants(1, 2, [loops, EXPECT].as_ptr().cast(), 0);
            list.Dispatch(groups, 1, 1);
        });
        let mut flips = 0u64;
        while !gpu.reached(value) {
            set(true);
            set(false);
            flips += 1;
            if t0.elapsed().as_secs() > 60 {
                break;
            }
        }
        gpu.wait(value);
        let ran_ms = t0.elapsed().as_secs_f64() * 1e3;
        let removed = device.GetDeviceRemovedReason();
        assert!(
            removed.is_ok(),
            "{label}: the device was removed: {removed:?}"
        );
        gpu.run(|list| {
            let to_copy = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                        pResource: std::mem::transmute_copy(&out),
                    }),
                },
                ..Default::default()
            };
            list.ResourceBarrier(&[to_copy]);
            list.CopyBufferRegion(&back, 0, &out, 0, 256);
        });
        let mut m = std::ptr::null_mut();
        back.Map(0, None, Some(&mut m)).unwrap();
        let n = std::slice::from_raw_parts(m.cast::<u32>(), 6).to_vec();
        back.Unmap(0, None);
        eprintln!(
            "{label}: {groups} groups x 64 x {loops} reads each of a buffer and a texture slot in \
             {ran_ms:.0} ms, {flips} rewrites (real, then null) of 16 slots meanwhile; buffer reads: \
             {} null, {} real, {} other; texture reads: {} null, {} real, {} other",
            n[0], n[1], n[2], n[3], n[4], n[5]
        );
        assert_eq!((n[2], n[5]), (0, 0), "{label}: a slot read as neither view");
        let _ = out.cast::<ID3D12Resource>();
    }
}

#[test]
#[ignore]
fn gpu_a_slot_rewritten_under_a_running_dispatch_reads_null_or_real() {
    let gpu = Gpu::new().expect("a hardware device");
    one(gpu, "hardware", 8192, 8192);
    // WARP reads descriptors on CPU threads: `VICTORY_REWRITE_WARP=1` to try it too.
    if std::env::var_os("VICTORY_REWRITE_WARP").is_some()
        && let Some(gpu) = Gpu::warp()
    {
        one(gpu, "warp", 16, 4096);
    }
}
