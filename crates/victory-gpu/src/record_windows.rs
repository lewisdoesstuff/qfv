//! Stage 2a's windows (`VICTORY_RECORD_BUFFERS=1`,
//! `victory_shader::emit::record_buffers_on`; cpath/stage2a-design.md): the
//! translated shaders read a table's buffers by the title address their
//! record holds, through raw views of title memory picked by that address:
//!
//! - [`RECORD_WINDOWS_TABLE`] windows over the C4 table (`crate::c4table`,
//!   title address `a` = byte `a mod 2^32` of part `a >> 32`), one every
//!   2^[`RECORD_WINDOW_STEP_LOG2`] bytes, each [`RECORD_WINDOW_BYTES`] long
//!   but a part's last two (`record_window_bytes`), so a view of at most
//!   2^28 - 64 bytes lies whole in the window it starts in;
//! - as many over VICTORY_VRAM_HOME's arena (its own buffer, title address
//!   minus the arena's = buffer byte): home memory is not in the table;
//! - the ring's (`VICTORY_RING_HOME`, reaudit's S1), when it exists.
//!
//! Each shader-visible view heap gets the run once, in dynamic slots it
//! keeps for its life (as `crate::memory`'s copies), and eight dwords of its
//! strides buffer: at `RECORD_WINDOWS_AT` the table's and the home arena's
//! first slots and the arena's first and end 64 KiB pages; 32 bytes before
//! it the ring's first slot and pages and the first dynamic slot (a table
//! at or past it is no title table). A record the windows do not serve
//! ([`windowed`]: the same rules as the shaders') is read at its slot,
//! which the host then makes. Without the table (or the arena) those
//! windows are views of nothing: reads give 0.

use victory_shader::emit::{
    RECORD_WINDOW_BYTES, RECORD_WINDOW_STEP_LOG2, RECORD_WINDOWS_AT, RECORD_WINDOWS_PER_PART,
    RECORD_WINDOWS_TABLE, record_window_bytes,
};

use crate::descriptor::host::HostHeap;

/// Whether shaders read table buffers by record (the translation's switch).
pub(crate) fn on() -> bool {
    victory_shader::emit::record_buffers_on()
}

/// The windows over `len` bytes of a buffer: their count.
fn windows(len: u64) -> u32 {
    len.div_ceil(1 << RECORD_WINDOW_STEP_LOG2) as u32
}

/// `heap`'s eight window dwords, its windows made the first time.
pub(crate) fn ready(heap: &HostHeap) -> [u32; 8] {
    *heap.record_windows.get_or_init(|| make(heap))
}

/// Whether shaders read the buffer view whose record at title slot `slot`
/// of `heap` is `words` through a window (else at its slot, which the host
/// must make).
pub(crate) fn windowed(heap: &HostHeap, words: [u32; 8], slot: u32) -> bool {
    victory_shader::emit::record_buffer_windowed(words, slot, ready(heap))
}

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// The slim walk's records since the last line: read through a window; of
/// those, through a table window past its first part (4 GiB); read at their
/// slot because the check failed (an
/// upper half the title's copies left behind), because no window holds
/// their address (above the table's 2^37 and not home: the ring's bytes),
/// because the view is not whole in its window; and of those at their
/// slot, how many lie past the host's cap (no slot: read null).
static WALK: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// A record the slim walk saw: through a window (`at_slot` `None`), or at
/// its slot (`Some(past the host's cap)`).
pub(crate) fn note_walk(words: &[u32; 8], at_slot: Option<bool>, heap: &HostHeap) {
    let cfg = ready(heap);
    let address = u64::from(words[5] & 0xFF) << 32 | u64::from(words[4]);
    let page = (address >> 16) as u32;
    let home = (cfg[2]..cfg[3]).contains(&page) || (cfg[5]..cfg[6]).contains(&page);
    let i = match at_slot {
        None if !home && address + u64::from(words[6]) >= 1 << 32 => {
            WALK[0].fetch_add(1, Relaxed);
            1
        }
        None => 0,
        Some(past) => {
            if past {
                WALK[6].fetch_add(1, Relaxed);
            }
            if words[7] != victory_shader::emit::record_buffer_check(words[0], words[1], words[2]) {
                2
            } else if !home && address >> 37 != 0 {
                3
            } else {
                4
            }
        }
    };
    WALK[i].fetch_add(1, Relaxed);
}

/// The frame line over `frames` (with the entries' line).
pub(crate) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let v: Vec<f64> = WALK
        .iter()
        .map(|a| a.swap(0, Relaxed) as f64 / frames)
        .collect();
    tracing::info!(
        "table buffers read by record per frame (VICTORY_RECORD_BUFFERS): {:.0} through a window ({:.0} of them past the table's first 4 GiB part); at their slot: {:.1} the check failed, {:.1} no window (above 2^37, not home), {:.1} not whole in a window; {:.1} of those past the host's cap (read null)",
        v[0],
        v[1],
        v[2],
        v[3],
        v[4],
        v[6],
    );
}

fn make(heap: &HostHeap) -> [u32; 8] {
    // Until there are windows, every record is read at its slot.
    let none = [0, 0, 0, 0, 0, 0, 0, 1];
    let table = crate::host::host()
        .filter(|_| crate::c4table::on())
        .and_then(|h| crate::c4table::table_buffers(&h.device));
    let arena = crate::vram_home::arena_for_windows();
    let home_windows = arena.as_ref().map_or(1, |a| windows(a.2).max(1));
    let Some(run) = heap.dynamic(RECORD_WINDOWS_TABLE + home_windows) else {
        tracing::warn!(
            "VICTORY_RECORD_BUFFERS: no dynamic slots for the windows; table buffers are read at their slots"
        );
        heap.strides_write(RECORD_WINDOWS_AT - 32, &none[4..]);
        return none;
    };
    let step = 1u64 << RECORD_WINDOW_STEP_LOG2;
    // Window w is part w / 16's window w % 16 (the table is 32 reserved
    // buffers of 4 GiB): a buffer view must end below its resource's byte
    // 2^32 (the debug layer refuses CreateShaderResourceView past it, and
    // the device is removed), so a part's last two are short of 2^29
    // (`record_window_bytes`).
    for w in 0..RECORD_WINDOWS_TABLE {
        let part = (w / RECORD_WINDOWS_PER_PART) as usize;
        let start = u64::from(w % RECORD_WINDOWS_PER_PART) * step;
        let len = u64::from(record_window_bytes(w));
        debug_assert!(start + len < 1 << 32);
        heap.raw_srv_at(run + w, table.map(|t| &t[part]), start, len);
    }
    let home0 = run + RECORD_WINDOWS_TABLE;
    let (lo, end) = match &arena {
        Some((buffer, at, len, count)) => {
            if *count > 1 {
                tracing::warn!(
                    count,
                    "VICTORY_RECORD_BUFFERS: windows over the first VRAM home arena only; the others' buffers read 0"
                );
            }
            for w in 0..home_windows {
                let start = u64::from(w) * step;
                let bytes = u64::from(RECORD_WINDOW_BYTES).min(len - start);
                heap.raw_srv_at(home0 + w, Some(buffer), start, bytes);
            }
            ((at >> 16) as u32, ((at + len) >> 16) as u32)
        }
        None => {
            heap.raw_srv_at(home0, None, 0, 4);
            (0, 0)
        }
    };
    // shortcut: no ring arena yet (reaudit's S1 adds its run).
    let cfg = [run, home0, lo, end, 0, 0, 0, heap.dynamic_from()];
    let written = heap.strides_write(RECORD_WINDOWS_AT, &cfg[..4])
        && heap.strides_write(RECORD_WINDOWS_AT - 32, &cfg[4..]);
    if !written {
        tracing::warn!("VICTORY_RECORD_BUFFERS: a view heap without a strides buffer");
        return none;
    }
    tracing::info!(
        run,
        table = table.is_some(),
        home_windows,
        home_pages = ?(lo, end),
        dynamic_from = cfg[7],
        "VICTORY_RECORD_BUFFERS: a view heap's windows made"
    );
    cfg
}

#[cfg(test)]
mod tests {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::core::Interface;

    /// What the debug layer takes of a raw buffer view near byte 2^32 of a
    /// table part (2^32 + 64 KiB, reserved): views ending 64 and 4 bytes
    /// short of it, at it, and past it, one after another until one is
    /// refused (the device is then removed). Prints. Run alone, with the
    /// SDK layers installed (it enables the debug layer itself).
    #[test]
    #[ignore]
    fn a_views_end_near_a_parts_4_gib() {
        let mut debug: Option<ID3D12Debug> = None;
        // SAFETY: before any device is made in this process (run alone).
        unsafe {
            if D3D12GetDebugInterface(&mut debug).is_ok()
                && let Some(d) = &debug
            {
                d.EnableDebugLayer();
            } else {
                println!("record windows probe: no debug layer; skipped");
                return;
            }
        }
        let Some(gpu) = crate::card_compare_tests::Gpu::new() else {
            return;
        };
        let device = gpu.device.clone();
        let Ok(q) = device.cast::<ID3D12InfoQueue>() else {
            println!("record windows probe: no info queue; skipped");
            return;
        };
        // SAFETY: plain settings of our queue.
        unsafe {
            let _ = q.SetBreakOnSeverity(D3D12_MESSAGE_SEVERITY_ERROR, false);
            let _ = q.SetBreakOnSeverity(D3D12_MESSAGE_SEVERITY_CORRUPTION, false);
        }
        let mut part: Option<ID3D12Resource> = None;
        // SAFETY: plain creation.
        unsafe {
            device
                .CreateReservedResource(
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: (1 << 32) + crate::c4table::GUARD,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut part,
                )
                .unwrap();
        }
        let part = part.unwrap();
        // SAFETY: plain creation.
        let heap: ID3D12DescriptorHeap = unsafe {
            device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 8,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    NodeMask: 0,
                })
                .unwrap()
        };
        // SAFETY: plain queries.
        let (cpu, inc) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart(),
                device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV),
            )
        };
        let errors = || -> Vec<String> {
            let mut out = Vec::new();
            // SAFETY: the queue's own messages, read into buffers we size.
            unsafe {
                for i in 0..q.GetNumStoredMessages() {
                    let mut len = 0usize;
                    let _ = q.GetMessage(i, None, &mut len);
                    let mut buf = vec![0u64; len.div_ceil(8)];
                    let m = buf.as_mut_ptr().cast::<D3D12_MESSAGE>();
                    if q.GetMessage(i, Some(m), &mut len).is_ok()
                        && (*m).Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0
                    {
                        let text = std::ffi::CStr::from_ptr((*m).pDescription.cast());
                        out.push(text.to_string_lossy().into_owned());
                    }
                }
                q.ClearStoredMessages();
            }
            out
        };
        let _ = errors();
        let four = 1u64 << 32;
        for (k, (name, start, len)) in [
            ("window 14, 2^29 - 64", four - (1 << 29), (1u64 << 29) - 64),
            ("window 15, 2^28 - 64", four - (1 << 28), (1u64 << 28) - 64),
            ("window 15, 2^28 - 4", four - (1 << 28), (1u64 << 28) - 4),
            (
                "window 15, 2^28 (ends at 2^32)",
                four - (1 << 28),
                1u64 << 28,
            ),
            (
                "window 14, 2^29 (ends at 2^32)",
                four - (1 << 29),
                1u64 << 29,
            ),
            ("4 bytes past 2^32", four - (1 << 28), (1u64 << 28) + 4),
        ]
        .into_iter()
        .enumerate()
        {
            let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        FirstElement: start / 4,
                        NumElements: (len / 4) as u32,
                        StructureByteStride: 0,
                        Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                    },
                },
            };
            let at = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: cpu.ptr + k * inc as usize,
            };
            // SAFETY: a slot of our heap and a live buffer.
            unsafe { device.CreateShaderResourceView(&part, Some(&desc), at) };
            let e = errors();
            // SAFETY: a plain query.
            let removed = unsafe { device.GetDeviceRemovedReason() };
            println!(
                "record windows probe: {name} (end {:#x}): {} errors {e:?}, device {removed:?}",
                start + len,
                e.len()
            );
            if removed.is_err() {
                break;
            }
        }
    }
}
