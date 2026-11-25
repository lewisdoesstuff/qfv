//! The card's scatter pass (`crate::card_scatter`): the runs' bytes come
//! from the CPU side; every other byte of the card side stays as it was
//! (the shaders' bytes beside a run, a run sharing a dword with another,
//! runs at odd offsets and at the buffer's end, more runs than a group).
//! GPU test: one at a time, with a timeout (`AGENTS.md`); skipped without a
//! hardware device.

use windows::Win32::Graphics::Direct3D12::*;

use crate::card_compare_tests::Gpu;
use crate::card_scatter::{Scatter, pieces};

const SIZE: usize = 256 << 10;

/// Card side filled with `card(i)`, CPU side with `cpu(i)`; `runs` sent
/// with the pass; the card side read back.
fn scatter(gpu: &mut Gpu, runs: &[(usize, usize)]) -> Vec<u8> {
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
    gpu.run(|list| unsafe {
        assert!(pass.record(list, &[(&card, &cpu, pieces)], make));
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
    for (i, &b) in out.iter().enumerate() {
        let inside = runs.iter().any(|&(a, e)| a <= i && i < e);
        let want = if inside { cpu_byte(i) } else { card_byte(i) };
        assert_eq!(
            b,
            want,
            "byte {i:#x} ({})",
            if inside { "in a run" } else { "beside" }
        );
    }
    out
}

#[test]
fn the_pass_writes_exactly_the_runs() {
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
fn many_runs_sharing_dwords_leave_the_bytes_between_them() {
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
