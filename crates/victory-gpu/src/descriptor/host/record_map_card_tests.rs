//! The record map read on the card while the host inserts and removes keys
//! under its rules (`record_map`): no lookup finds a key with another
//! key's entry, and the keys never removed are always found. On WARP and
//! on the hardware device, one at a time, with a timeout (`AGENTS.md`).

use super::record_map::RecordMap;
use crate::card_compare_tests::Gpu;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;

/// Groups of the map under test, as a power of two.
const LOG2: u32 = 6;
/// Keys looked up: the first [`STABLE`] are inserted once and stay.
const KEYS: u32 = 256;
const STABLE: u32 = 64;
/// Lookups of each key a dispatch.
const PASSES: u32 = 400;

fn key_of(k: u32) -> (u32, u32) {
    (k * 2 + 1, 1 + k % 3)
}

fn entry_of(k: u32) -> u32 {
    k + 1
}

fn source() -> String {
    format!(
        r#"
#define RS "SRV(t0), UAV(u0), SRV(t1), RootConstants(num32BitConstants=4, b0)"
ByteAddressBuffer map : register(t0);
RWByteAddressBuffer outp : register(u0);
ByteAddressBuffer stable : register(t1);
cbuffer C : register(b0) {{ uint keys; uint passes; uint log2; uint zero; }};
{hash}
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint id : SV_DispatchThreadID) {{
    if (id >= keys) return;
    uint i = id * 2 + 1;
    uint g = 1 + id % 3;
    uint want = id + 1;
    uint must = stable.Load(id * 4);
    uint wrong = 0, lost = 0, seen = 0;
    uint base = record_map_group(i, g, log2) * 64;
    for (uint p = 0; p < passes; p++) {{
        // `zero` is 0, unknown to the compiler: every pass loads again.
        uint at = base + p * zero;
        uint4 k01 = map.Load4(at);
        uint4 k23 = map.Load4(at + 16);
        uint4 e = map.Load4(at + 32);
        uint found = 0xffffffffu;
        if (k01.x == i && k01.y == g) found = e.x;
        if (k01.z == i && k01.w == g) found = e.y;
        if (k23.x == i && k23.y == g) found = e.z;
        if (k23.z == i && k23.w == g) found = e.w;
        if (found == 0xffffffffu) {{ lost += must; }}
        else {{ seen += 1; wrong += found != want ? 1 : 0; }}
    }}
    outp.Store3(id * 12, uint3(wrong, lost, seen));
}}
"#,
        hash = victory_shader::emit::RECORD_MAP_GROUP_HLSL
    )
}

fn pipeline(gpu: &Gpu) -> (ID3D12RootSignature, ID3D12PipelineState) {
    let source = source();
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source lives through the call; the blobs' own bytes.
    unsafe {
        let made = D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            windows::core::s!("record map"),
            None,
            None,
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        );
        if made.is_err() {
            let e = errors.unwrap();
            let text =
                std::slice::from_raw_parts(e.GetBufferPointer().cast::<u8>(), e.GetBufferSize());
            panic!("{}", String::from_utf8_lossy(text));
        }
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
    }
}

fn mapped(buffer: &ID3D12Resource) -> *mut u8 {
    let mut data = std::ptr::null_mut();
    // SAFETY: an upload or readback buffer of ours, mapped whole.
    unsafe { buffer.Map(0, None, Some(&mut data)).unwrap() };
    data.cast()
}

/// (wrong entries, stable keys lost, keys seen, dispatches, writer changes).
fn run_on(mut gpu: Gpu) -> (u64, u64, u64, u64, u64) {
    let bytes = (1u64 << LOG2) * 64;
    let map_buffer = gpu.buffer(D3D12_HEAP_TYPE_UPLOAD, bytes);
    let stable_buffer = gpu.buffer(D3D12_HEAP_TYPE_UPLOAD, u64::from(KEYS) * 4);
    let out = gpu.buffer(D3D12_HEAP_TYPE_DEFAULT, u64::from(KEYS) * 12);
    let back = gpu.buffer(D3D12_HEAP_TYPE_READBACK, u64::from(KEYS) * 12);
    let words = mapped(&map_buffer).cast::<u32>();
    // SAFETY: the buffer's whole mapping (64-byte aligned: a resource's
    // start), living through the test.
    let mut map = unsafe { RecordMap::new(words, LOG2, 2 * KEYS) };
    let stable = mapped(&stable_buffer).cast::<u32>();
    for k in 0..KEYS {
        let (i, g) = key_of(k);
        let kept = k < STABLE && map.insert(i, g, entry_of(k), 0);
        // SAFETY: inside the stable buffer's mapping.
        unsafe { stable.add(k as usize).write(u32::from(kept)) };
    }
    let (root, pso) = pipeline(&gpu);
    let started: &'static AtomicU64 = Box::leak(Box::new(AtomicU64::new(0)));
    let finished: &'static AtomicU64 = Box::leak(Box::new(AtomicU64::new(0)));
    let stop: &'static AtomicBool = Box::leak(Box::new(AtomicBool::new(false)));
    let writer = std::thread::spawn(move || {
        let mut rng = 0x9e37_79b9u32;
        let mut inside = vec![false; KEYS as usize];
        let mut changes = 0u64;
        while !stop.load(Relaxed) {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            let k = STABLE + rng % (KEYS - STABLE);
            let (i, g) = key_of(k);
            if inside[k as usize] {
                // Its grave: a submission begun after this has finished.
                let s = started.load(SeqCst);
                while finished.load(SeqCst) < s + 1 && !stop.load(Relaxed) {
                    std::thread::yield_now();
                }
                if stop.load(Relaxed) {
                    break;
                }
                map.remove(entry_of(k), started.load(SeqCst));
                inside[k as usize] = false;
            } else {
                inside[k as usize] = map.insert(i, g, entry_of(k), finished.load(SeqCst));
            }
            changes += 1;
        }
        changes
    });
    let (mut wrong, mut lost, mut seen) = (0u64, 0u64, 0u64);
    let until = std::time::Instant::now() + std::time::Duration::from_secs(3);
    let mut dispatches = 0u64;
    let readback = mapped(&back).cast::<u32>();
    while std::time::Instant::now() < until {
        let n = started.fetch_add(1, SeqCst) + 1;
        // SAFETY: GPU virtual addresses of live buffers.
        let (map_va, stable_va, out_va) = unsafe {
            (
                map_buffer.GetGPUVirtualAddress(),
                stable_buffer.GetGPUVirtualAddress(),
                out.GetGPUVirtualAddress(),
            )
        };
        let v = gpu.start(|l| {
            // SAFETY: a recording list; the resources live through the run.
            unsafe {
                l.SetComputeRootSignature(&root);
                l.SetPipelineState(&pso);
                l.SetComputeRootShaderResourceView(0, map_va);
                l.SetComputeRootUnorderedAccessView(1, out_va);
                l.SetComputeRootShaderResourceView(2, stable_va);
                l.SetComputeRoot32BitConstants(3, 4, [KEYS, PASSES, LOG2, 0].as_ptr().cast(), 0);
                l.Dispatch(KEYS.div_ceil(64), 1, 1);
                let barrier = D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        Transition: std::mem::ManuallyDrop::new(
                            D3D12_RESOURCE_TRANSITION_BARRIER {
                                // SAFETY: borrowed for the call.
                                pResource: std::mem::transmute_copy(&out),
                                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                            },
                        ),
                    },
                };
                l.ResourceBarrier(&[barrier]);
                l.CopyResource(&back, &out);
            }
        });
        gpu.wait(v);
        finished.store(n, SeqCst);
        dispatches += 1;
        for k in 0..KEYS as usize {
            // SAFETY: inside the readback mapping, after the run.
            let r = unsafe { std::slice::from_raw_parts(readback.add(k * 3), 3) };
            wrong += u64::from(r[0]);
            lost += u64::from(r[1]);
            seen += u64::from(r[2]);
        }
    }
    stop.store(true, Relaxed);
    let changes = writer.join().unwrap();
    (wrong, lost, seen, dispatches, changes)
}

fn check(name: &str, gpu: Option<Gpu>) {
    let Some(gpu) = gpu else {
        eprintln!("{name}: no device; skipped");
        return;
    };
    let (wrong, lost, seen, dispatches, changes) = run_on(gpu);
    eprintln!(
        "{name}: {dispatches} dispatches, {changes} inserts and removes beside them, {seen} keys found, \
         {wrong} wrong, {lost} stable keys lost"
    );
    assert!(dispatches >= 5 && changes > 0 && seen > 0);
    assert_eq!((wrong, lost), (0, 0));
}

#[test]
fn warp_the_card_reads_no_wrong_entry_beside_inserts_and_removes_warp() {
    check("WARP", Gpu::warp());
}

#[test]
fn gpu_the_card_reads_no_wrong_entry_beside_inserts_and_removes_hardware() {
    check("hardware", Gpu::new());
}
