//! A copy queue of its own for the relay's fetches of card copies' pieces
//! (`VICTORY_RELAY_COPY_QUEUE`, on; `=0` fetches on the main queue, as
//! before).
//!
//! The relay lands flights the card has run (`crate::host::relay`). For
//! copies in the card's memory it first fetches the pieces their compares
//! flagged, and it waits for that fetch. On the main queue the fetch ran
//! behind everything sent since, up to 256 lists: landing flight K waited
//! for the card to finish every later flight, and so did whatever waited
//! for K to land (a submission reading title memory K's shaders write).
//! The waits were serial again.
//!
//! On a copy queue the fetch runs at once, beside the main queue's work:
//! the flights it fetches for have run (the relay lands only those). What
//! it can no longer say is which later sends of title bytes to card copies
//! (`card_before`, on the main queue) the card had received when it read:
//! any send after the last flight it lands may have reached the card or
//! not. The merge then treats all of them as not received
//! (`Shadow::card_merge_relay` leaves their bytes to the title), which is
//! what it does for sends after the fetch on the main queue too: those
//! bytes are the title's, which win over the card's older ones there.
//!
//! Buffers may be read on one queue while another writes them (buffers
//! are simultaneous-access): a piece a later flight's shaders are writing
//! may come back with some of that flight's bytes, as it could before
//! (that flight's landing then finds them merged already).

use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::System::Threading::{INFINITE, WaitForSingleObject};
use windows::core::Interface;

/// Whether fetches go to a copy queue of their own.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RELAY_COPY_QUEUE").is_none_or(|v| v != "0"))
}

/// The queue, with a list and an allocator of the copy type.
pub(crate) struct CopyQueue {
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
}

impl CopyQueue {
    /// A copy queue on `device`; `None` (and the main queue is used) if
    /// the device will not make one.
    pub(crate) fn new(device: &ID3D12Device) -> Option<CopyQueue> {
        // SAFETY: plain object creation.
        let made = unsafe {
            (|| -> windows::core::Result<CopyQueue> {
                let queue: ID3D12CommandQueue =
                    device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_COPY,
                        ..Default::default()
                    })?;
                let allocator: ID3D12CommandAllocator =
                    device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
                let list: ID3D12GraphicsCommandList =
                    device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
                list.Close()?;
                Ok(CopyQueue {
                    queue,
                    allocator,
                    list,
                })
            })()
        };
        match made {
            Ok(q) => {
                crate::host::name(&q.queue, || "the relay's copy queue".into());
                Some(q)
            }
            Err(e) => {
                tracing::warn!(error = %e, "no copy queue for the relay's fetches: they go on the main queue");
                None
            }
        }
    }

    /// Copies `copies` (destination offset in `to`, source buffer, source
    /// offset, bytes) on the copy queue, signals `fence` with `value` and
    /// waits for it.
    ///
    /// # Safety
    /// The buffers are alive until this returns; the list's last run was
    /// waited for (by this function: one caller thread); `fence` and
    /// `event` are the caller's own.
    pub(crate) unsafe fn run<'a>(
        &self,
        to: &ID3D12Resource,
        copies: impl Iterator<Item = (u64, &'a ID3D12Resource, u64, u64)>,
        fence: &ID3D12Fence,
        value: u64,
        event: HANDLE,
    ) -> windows::core::Result<()> {
        // SAFETY: as the caller vouches.
        unsafe {
            self.allocator.Reset()?;
            self.list.Reset(&self.allocator, None)?;
            for (at, from, offset, bytes) in copies {
                self.list.CopyBufferRegion(to, at, from, offset, bytes);
            }
            self.list.Close()?;
            self.queue
                .ExecuteCommandLists(&[Some(self.list.cast::<ID3D12CommandList>()?)]);
            self.queue.Signal(fence, value)?;
            fence.SetEventOnCompletion(value, event)?;
            WaitForSingleObject(event, INFINITE);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::System::Threading::CreateEventW;

    fn buffer(device: &ID3D12Device, kind: D3D12_HEAP_TYPE, size: u64) -> ID3D12Resource {
        let state = match kind {
            D3D12_HEAP_TYPE_UPLOAD => D3D12_RESOURCE_STATE_GENERIC_READ,
            D3D12_HEAP_TYPE_READBACK => D3D12_RESOURCE_STATE_COPY_DEST,
            _ => D3D12_RESOURCE_STATE_COMMON,
        };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: plain object creation.
        unsafe {
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: kind,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: size,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    state,
                    None,
                    &mut made,
                )
                .expect("buffer");
        }
        made.expect("buffer")
    }

    /// A buffer in the card's memory, written by the main queue: the copy
    /// queue fetches its pieces (at odd offsets) into a read-back buffer
    /// right after the main queue's fence says it ran. GPU test: one at a
    /// time, with a timeout (`AGENTS.md`); skipped without a hardware
    /// device.
    #[test]
    fn gpu_the_copy_queue_fetches_what_the_main_queue_wrote() {
        crate::gate::card("copy_queue test");
        // SAFETY: objects of our own on a device of our own.
        unsafe {
            let mut device: Option<ID3D12Device> = None;
            if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).is_err() {
                return;
            }
            let device = device.unwrap();
            let main: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap();
            let size = 1u64 << 20;
            let upload = buffer(&device, D3D12_HEAP_TYPE_UPLOAD, size);
            let card = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, size);
            let back = buffer(&device, D3D12_HEAP_TYPE_READBACK, size);
            let mut p = std::ptr::null_mut();
            upload.Map(0, None, Some(&mut p)).unwrap();
            for i in 0..size as usize {
                *(p as *mut u8).add(i) = (i * 31 + i / 4099) as u8;
            }
            let allocator: ID3D12CommandAllocator = device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .unwrap();
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                .unwrap();
            list.CopyBufferRegion(&card, 0, &upload, 0, size);
            list.Close().unwrap();
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let event = CreateEventW(None, false, false, None).unwrap();
            main.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            main.Signal(&fence, 1).unwrap();
            fence.SetEventOnCompletion(1, event).unwrap();
            WaitForSingleObject(event, INFINITE);
            let copy = CopyQueue::new(&device).expect("a copy queue");
            let pieces = [
                (0u64, 0u64, 4096u64),
                (4096, 65_536 + 13, 1000),
                (8192, 500_000, 70_000),
            ];
            let ran = copy.run(
                &back,
                pieces.iter().map(|&(at, from, n)| (at, &card, from, n)),
                &fence,
                2,
                event,
            );
            ran.unwrap();
            let mut r = std::ptr::null_mut();
            back.Map(0, None, Some(&mut r)).unwrap();
            for &(at, from, n) in &pieces {
                let got = std::slice::from_raw_parts((r as *const u8).add(at as usize), n as usize);
                let want =
                    std::slice::from_raw_parts((p as *const u8).add(from as usize), n as usize);
                assert_eq!(got, want, "piece at {at}");
            }
            // Twice in a row (the allocator and the list are reset).
            copy.run(
                &back,
                [(0u64, &card, 7u64, 64u64)].into_iter(),
                &fence,
                3,
                event,
            )
            .unwrap();
            let got = std::slice::from_raw_parts(r as *const u8, 64);
            let want = std::slice::from_raw_parts((p as *const u8).add(7), 64);
            assert_eq!(got, want);
        }
    }
}
