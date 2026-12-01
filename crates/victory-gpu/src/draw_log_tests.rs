//! The draw log's pass (`crate::draw_log`): from the records a log names,
//! texture entries (dword 3 past the nulls) and the 64 KiB title pages of
//! buffer views whose dword 7 checks, each once a pass; records not ours
//! give nothing. GPU test: one at a time, with a timeout (`AGENTS.md`);
//! skipped without a hardware device.

use windows::Win32::Graphics::Direct3D12::*;

use crate::card_compare_tests::Gpu;
use crate::draw_log::{ListLog, Listed, OUT_BYTES, Pass, listed};

const VIEW: u32 = crate::descriptor::VIEW_TAG;

/// A record of ours: `entry` in dword 3, and a buffer view of `bytes` at
/// `address` inline if `bytes` is not 0 (its check as the host writes it,
/// or a wrong one with `bad`).
fn record(entry: u32, address: u64, bytes: u32, bad: bool) -> [u32; 8] {
    let (i, generation) = (0x1234, 7);
    let mut r = [VIEW, i, generation, entry, 0, 0, 0, 0];
    if bytes != 0 {
        r[4] = address as u32;
        r[5] = (address >> 32) as u32 & 0xFF;
        r[6] = bytes;
        r[7] = victory_shader::emit::record_buffer_check(VIEW, i, generation) ^ u32::from(bad);
    }
    r
}

fn upload(gpu: &Gpu, words: &[u32]) -> ID3D12Resource {
    let b = gpu.buffer(D3D12_HEAP_TYPE_UPLOAD, (words.len() * 4).max(256) as u64);
    // SAFETY: the buffer's own mapping, at least that long.
    unsafe {
        let mut p = std::ptr::null_mut();
        b.Map(0, None, Some(&mut p)).unwrap();
        std::ptr::copy_nonoverlapping(words.as_ptr(), p.cast::<u32>(), words.len());
    }
    b
}

/// One pass over `log` (heap indices into `records`) with `epoch`.
fn pass(gpu: &mut Gpu, pass: &Pass, records: &[[u32; 8]], log: &[u32], epoch: u32) -> Listed {
    let flat: Vec<u32> = records.iter().flatten().copied().collect();
    let records = upload(gpu, &flat);
    let words = upload(gpu, log);
    let back = gpu.buffer(D3D12_HEAP_TYPE_READBACK, OUT_BYTES);
    // SAFETY: GPU virtual addresses of live buffers.
    let va = unsafe { records.GetGPUVirtualAddress() };
    gpu.run(|list| unsafe {
        pass.record(list, &[(va, 0, log.len() as u32)], &words, epoch, &back);
    });
    // SAFETY: the read-back buffer's own mapping, after the list ran.
    unsafe {
        let mut p = std::ptr::null_mut();
        back.Map(0, None, Some(&mut p)).unwrap();
        listed(p.cast::<u8>())
    }
}

#[test]
fn gpu_the_pass_lists_entries_and_pages_once_and_ignores_what_is_not_ours() {
    let Some(mut gpu) = Gpu::new() else {
        return; // no hardware device
    };
    let made = Pass::make(&gpu.device).expect("the pass compiles");
    let mut not_ours = record(40, 0, 0, false);
    not_ours[0] = 0xDEAD_BEEF;
    let records = [
        record(20, 0, 0, false),
        // A null index (below the entries): no entry.
        record(5, 0, 0, false),
        // An entry and a buffer over three pages, its end past 2^32 (the
        // carry into the address's top byte).
        record(21, 0xFFFF_FFF0, 0x2_0000, false),
        // A wrong check: the entry counts, the pages do not.
        record(22, 0x50_0000_0000, 64, true),
        not_ours,
        // A buffer view only.
        record(0, 0xFF_FFFF_0000, 16, false),
    ];
    // Each record named twice.
    let log = [0, 1, 2, 3, 4, 5, 5, 4, 3, 2, 1, 0];
    let mut got = pass(&mut gpu, &made, &records, &log, 1);
    got.entries.sort_unstable();
    got.pages.sort_unstable();
    assert_eq!(got.entries, [20, 21, 22]);
    assert_eq!(got.pages, [0xFFFF, 0x1_0000, 0x1_0001, 0xFF_FFFF]);
    assert_eq!((got.cut, got.over), (0, [0, 0]));
    // Twelve records read: ten ours (two with a null entry: the null index
    // and the buffer-only view), two not ours (not zero).
    assert_eq!(got.read, [10, 0, 4]);
    // The next pass lists them again (another epoch; the page bits were
    // cleared at its start).
    let mut again = pass(&mut gpu, &made, &records, &log[..3], 2);
    again.entries.sort_unstable();
    assert_eq!(again.entries, [20, 21]);
    assert_eq!(again.pages.len(), 3);
}

#[test]
fn a_draw_that_repeats_the_last_adds_nothing_and_heaps_make_runs() {
    let mut log = ListLog::default();
    assert!(log.draw(1, 0x1000, &[1, 2]));
    assert!(!log.draw(1, 0x1000, &[1, 2]));
    assert!(log.draw(2, 0x1000, &[3]));
    assert!(log.draw(3, 0x2000, &[4, 5]));
    assert!(log.draw(4, 0x1000, &[6]));
    let runs: Vec<(u64, Vec<u32>)> = log.runs().map(|(v, w)| (v, w.to_vec())).collect();
    assert_eq!(
        runs,
        [
            (0x1000, vec![1, 2, 3]),
            (0x2000, vec![4, 5]),
            (0x1000, vec![6])
        ]
    );
    assert_eq!(log.counts[..2], [4, 1]);
    log.clear();
    assert_eq!(log.runs().count(), 0);
}
