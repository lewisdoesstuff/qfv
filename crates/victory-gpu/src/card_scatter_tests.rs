//! The card's scatter pass (`crate::card_scatter`): the runs' bytes come
//! from the CPU side; every other byte of the card side stays as it was
//! (the shaders' bytes beside a run, a run sharing a dword with another,
//! runs at odd offsets and at the buffer's end, more runs than a group).
//! GPU test: one at a time, with a timeout (`AGENTS.md`); skipped without a
//! hardware device.

use windows::Win32::Graphics::Direct3D12::*;

use crate::card_compare_tests::Gpu;
use crate::card_scatter::{Scatter, pieces};
use crate::merge_mask::Masked;

const SIZE: usize = 256 << 10;

/// Card side filled with `card(i)`, CPU side with `cpu(i)`; `runs` sent
/// with the pass; the card side read back.
fn scatter(gpu: &mut Gpu, runs: &[(usize, usize)]) -> Vec<u8> {
    scatter_masked(gpu, runs, &[], None)
}

/// A title shader's byte at `i` (`shader_writes`).
fn shader_byte(i: usize) -> u8 {
    (i as u8) ^ 0xa5
}

/// The test's title shader: in `[lo, hi)`, the bytes `writes(i)` names
/// take [`shader_byte`], through an atomic and/or pair per dword (as a
/// shader's byte writes come to), the rest of each dword left.
const SHADER: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), UAV(u0)"
cbuffer Range : register(b0) {
    uint lo;
    uint hi;
};
RWByteAddressBuffer to : register(u0);
bool writes(uint i) {
    return ((i * 2654435761u) >> 16) % 3u == 1u;
}
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint d = (lo & ~3u) + id.x * 4u;
    if (d >= hi) return;
    uint m = 0u;
    uint v = 0u;
    [unroll]
    for (uint k = 0u; k < 4u; k++) {
        uint b = d + k;
        if (b >= lo && b < hi && writes(b)) {
            m |= 0xFFu << (k * 8u);
            v |= ((b & 0xFFu) ^ 0xA5u) << (k * 8u);
        }
    }
    if (m == 0u) return;
    to.InterlockedAnd(d, ~m);
    to.InterlockedOr(d, v);
}
"#;

/// [`SHADER`]'s choice of bytes.
fn shader_writes(i: usize) -> bool {
    ((i as u32).wrapping_mul(2_654_435_761) >> 16) % 3 == 1
}

/// [`scatter`] with masked pages too, and, with `shader`, a title shader
/// dispatched over `shader`'s range just ahead of the passes, no barrier
/// between, so the card may run them at once. Its bytes are never masked
/// ones; they must survive whatever the order.
fn scatter_masked(
    gpu: &mut Gpu,
    runs: &[(usize, usize)],
    masked: &[Masked],
    shader: Option<(usize, usize)>,
) -> Vec<u8> {
    let card_byte = |i: usize| (i * 7 + 3) as u8;
    let cpu_byte = |i: usize| !(i * 7 + 3) as u8 ^ 0x5a;
    let upload = gpu.buffer(D3D12_HEAP_TYPE_UPLOAD, SIZE as u64);
    let cpu = gpu.buffer(D3D12_HEAP_TYPE_UPLOAD, SIZE as u64);
    let card = gpu.buffer(D3D12_HEAP_TYPE_DEFAULT, SIZE as u64);
    let back = gpu.buffer(D3D12_HEAP_TYPE_READBACK, SIZE as u64);
    // SAFETY: the upload buffers' own mappings, `SIZE` bytes each.
    unsafe {
        let mut p = std::ptr::null_mut();
        upload.Map(0, None, Some(&mut p)).unwrap();
        let mut q = std::ptr::null_mut();
        cpu.Map(0, None, Some(&mut q)).unwrap();
        for i in 0..SIZE {
            *(p as *mut u8).add(i) = card_byte(i);
            *(q as *mut u8).add(i) = cpu_byte(i);
        }
    }
    gpu.run(|list| unsafe { list.CopyBufferRegion(&card, 0, &upload, 0, SIZE as u64) });
    let mut pass = Scatter::make(&gpu.device).expect("the pass compiles");
    let device = gpu.device.clone();
    let make = |size: u64| {
        let made = Gpu::buffer_on(&device, D3D12_HEAP_TYPE_UPLOAD, size);
        let mut p = std::ptr::null_mut();
        // SAFETY: the buffer's own mapping.
        unsafe { made.Map(0, None, Some(&mut p)).ok()? };
        Some((made, p.cast::<u8>()))
    };
    let pieces = pieces(runs);
    let title_shader = shader.map(|_| {
        crate::card_scatter::compute(&gpu.device, SHADER, windows::core::s!("title shader"))
            .expect("the test shader compiles")
    });
    gpu.run(|list| unsafe {
        if let (Some((lo, hi)), Some((root, pso))) = (shader, &title_shader) {
            // The card side decayed to common after the fill's list; the
            // shader's writes promote it, as the pass's do.
            list.SetComputeRootSignature(root);
            list.SetPipelineState(pso);
            let range = [lo as u32, hi as u32];
            list.SetComputeRoot32BitConstants(0, 2, range.as_ptr().cast(), 0);
            list.SetComputeRootUnorderedAccessView(1, card.GetGPUVirtualAddress());
            list.Dispatch(((hi - (lo & !3)).div_ceil(4) as u32).div_ceil(64), 1, 1);
        }
        assert!(pass.record(list, &[(&card, &cpu, pieces, masked)], make));
        list.ResourceBarrier(&[crate::host::transition(
            &card,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        list.CopyBufferRegion(&back, 0, &card, 0, SIZE as u64);
    });
    let mut out = vec![0u8; SIZE];
    // SAFETY: the read-back buffer's own mapping, after the list ran.
    unsafe {
        let mut p = std::ptr::null_mut();
        back.Map(0, None, Some(&mut p)).unwrap();
        std::ptr::copy_nonoverlapping(p as *const u8, out.as_mut_ptr(), SIZE);
    }
    let is_masked = |i: usize| {
        masked.iter().any(|m| {
            m.at <= i && i < m.at + m.len && m.bits[(i - m.at) / 64] >> ((i - m.at) % 64) & 1 != 0
        })
    };
    let by_shader = |i: usize| shader.is_some_and(|(lo, hi)| lo <= i && i < hi && shader_writes(i));
    for (i, &b) in out.iter().enumerate() {
        let inside = runs.iter().any(|&(a, e)| a <= i && i < e) || is_masked(i);
        assert!(
            !(inside && by_shader(i)),
            "the test's bytes overlap at {i:#x}"
        );
        let want = if inside {
            cpu_byte(i)
        } else if by_shader(i) {
            shader_byte(i)
        } else {
            card_byte(i)
        };
        assert_eq!(
            b,
            want,
            "byte {i:#x} ({})",
            if inside {
                "sent"
            } else if by_shader(i) {
                "the shader's"
            } else {
                "beside"
            }
        );
    }
    out
}

#[test]
fn gpu_the_pass_writes_exactly_the_runs() {
    let Some(mut gpu) = Gpu::new() else {
        eprintln!("no D3D12 device: skipped");
        return;
    };
    // Single bytes in one dword, a run ending inside the next one's dword,
    // a long unaligned run (cut into pieces), the buffer's last bytes.
    scatter(
        &mut gpu,
        &[
            (1, 2),
            (3, 4),
            (6, 9),
            (10, 11),
            (100, 100 + 9001),
            (20_002, 20_003),
            (SIZE - 3, SIZE),
        ],
    );
}

#[test]
fn gpu_many_runs_sharing_dwords_leave_the_bytes_between_them() {
    let Some(mut gpu) = Gpu::new() else {
        eprintln!("no D3D12 device: skipped");
        return;
    };
    // ~16,000 short runs one to three bytes apart (as a streamed page's
    // compare finds them), from a fixed-seed generator.
    let mut runs = Vec::new();
    let mut at = 5usize;
    let mut seed = 0x9E37_79B9u32;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed as usize
    };
    while at < SIZE - 64 && runs.len() < 16_000 {
        let len = 1 + next() % 40;
        let end = (at + len).min(SIZE);
        runs.push((at, end));
        at = end + 1 + next() % 3;
    }
    scatter(&mut gpu, &runs);
}

/// A mask of the bytes of `[at, at + len)` that `pick` names.
fn mask(at: usize, len: usize, pick: impl Fn(usize) -> bool) -> Masked {
    let mut bits = vec![0u64; len.div_ceil(64)];
    for i in 0..len {
        if pick(at + i) {
            bits[i / 64] |= 1 << (i % 64);
        }
    }
    Masked {
        at,
        len,
        bits: std::sync::Arc::new(bits),
    }
}

/// The masked pass writes exactly the masked bytes: single bytes, whole
/// dwords (stores) beside partial ones (and/or), pages at odd offsets, a
/// whole 64 KiB page, one at the buffer's end, and runs through the
/// scatter pass in the same copy.
#[test]
fn gpu_the_masked_pass_writes_exactly_the_masked_bytes() {
    let Some(mut gpu) = Gpu::new() else {
        eprintln!("no D3D12 device: skipped");
        return;
    };
    let mut seed = 0x51_7cc1_b727_220au64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let random: Vec<bool> = (0..SIZE).map(|_| next() % 5 < 2).collect();
    let masked = [
        mask(1, 7, |i| i == 2 || i == 5),
        // Runs of whole dwords and partial ones.
        mask(4099, 9001, |i| (i / 16) % 3 != 0 || i % 7 == 0),
        mask(64 << 10, 64 << 10, |i| random[i]),
        mask(SIZE - 777, 777, |i| random[i] || i >= SIZE - 5),
    ];
    // Scatter runs beside them, not in them.
    let runs: Vec<(usize, usize)> = (0..80)
        .map(|k| 140_000 + k * 37)
        .map(|a| (a, a + 1 + a % 9))
        .collect();
    scatter_masked(&mut gpu, &runs, &masked, None);
    // Masks only: no scatter pieces.
    scatter_masked(&mut gpu, &[], &masked[1..3], None);
}

/// The and/or path: a title shader writes bytes interleaved with the
/// masked ones, in the same dwords, in a dispatch just ahead of the masked
/// pass with no barrier between (the card may run both at once). Every
/// shader byte and every masked byte must be there after both.
#[test]
fn gpu_shader_bytes_in_masked_dwords_survive_the_masked_pass() {
    let Some(mut gpu) = Gpu::new() else {
        eprintln!("no D3D12 device: skipped");
        return;
    };
    // Every byte the shader leaves in the range is masked: all four bytes
    // of a dword are someone's, and most dwords are split between the two.
    let (lo, hi) = (3, 3 + (64 << 10) - 5);
    let all = mask(lo, hi - lo, |i| !shader_writes(i));
    let some = mask((64 << 10) + 1, 60_001, |i| !shader_writes(i) && i % 5 != 0);
    for _ in 0..4 {
        scatter_masked(&mut gpu, &[], &[all.clone()], Some((lo, hi)));
        scatter_masked(
            &mut gpu,
            &[],
            &[some.clone()],
            Some((some.at, some.at + some.len)),
        );
    }
}
