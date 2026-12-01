//! The card compare shader (`crate::host::CARD_COMPARE`) at the piece
//! sizes `VICTORY_CARD_PIECE_KB` allows: hashed, bytes changed at piece
//! edges, compared: exactly the pieces holding a changed byte are flagged.
//! GPU test: one at a time, with a timeout (`AGENTS.md`); skipped without a
//! hardware device.

use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::core::Interface;

pub(crate) struct Gpu {
    pub(crate) device: ID3D12Device,
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    value: u64,
    event: windows::Win32::Foundation::HANDLE,
}

impl Gpu {
    pub(crate) fn new() -> Option<Gpu> {
        Self::on(None)
    }

    /// On WARP (software), when DXGI has it.
    pub(crate) fn warp() -> Option<Gpu> {
        Self::on(Some(crate::host::warp_adapter().ok()?))
    }

    fn on(adapter: Option<windows::Win32::Graphics::Dxgi::IDXGIAdapter>) -> Option<Gpu> {
        if adapter.is_none() {
            crate::gate::card("card_compare_tests::Gpu::new()");
        }
        // SAFETY: objects of our own.
        unsafe {
            let mut device: Option<ID3D12Device> = None;
            match &adapter {
                Some(a) => D3D12CreateDevice(a, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?,
                None => D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?,
            }
            let device = device?;
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .ok()?;
            let allocator: ID3D12CommandAllocator = device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .ok()?;
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                .ok()?;
            list.Close().ok()?;
            let fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            let event = CreateEventW(None, false, false, None).ok()?;
            Some(Gpu {
                device,
                queue,
                allocator,
                list,
                fence,
                value: 0,
                event,
            })
        }
    }

    /// Records with `record` and runs it, without waiting: the fence value
    /// it signals ([`Gpu::wait`]).
    pub(crate) fn start(&mut self, record: impl FnOnce(&ID3D12GraphicsCommandList)) -> u64 {
        // SAFETY: our list, allocator, queue, fence; the last run was waited for.
        unsafe {
            self.allocator.Reset().unwrap();
            self.list.Reset(&self.allocator, None).unwrap();
            record(&self.list);
            self.list.Close().unwrap();
            self.queue
                .ExecuteCommandLists(&[Some(self.list.cast().unwrap())]);
            self.value += 1;
            self.queue.Signal(&self.fence, self.value).unwrap();
        }
        self.value
    }

    /// Waits for the run [`Gpu::start`] gave `value` for.
    pub(crate) fn wait(&self, value: u64) {
        // SAFETY: our fence and event.
        unsafe {
            self.fence.SetEventOnCompletion(value, self.event).unwrap();
            WaitForSingleObject(self.event, INFINITE);
        }
    }

    /// Whether the run [`Gpu::start`] gave `value` for is done (no wait).
    pub(crate) fn reached(&self, value: u64) -> bool {
        // SAFETY: our fence.
        unsafe { self.fence.GetCompletedValue() >= value }
    }

    pub(crate) fn queue(&self) -> &ID3D12CommandQueue {
        &self.queue
    }

    pub(crate) fn buffer(&self, kind: D3D12_HEAP_TYPE, size: u64) -> ID3D12Resource {
        Self::buffer_on(&self.device, kind, size)
    }

    pub(crate) fn buffer_on(
        device: &ID3D12Device,
        kind: D3D12_HEAP_TYPE,
        size: u64,
    ) -> ID3D12Resource {
        let (state, flags) = match kind {
            D3D12_HEAP_TYPE_UPLOAD => (D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE),
            D3D12_HEAP_TYPE_READBACK => (D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE),
            _ => (
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ),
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
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        Flags: flags,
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

    /// Records with `record`, runs, waits.
    pub(crate) fn run(&mut self, record: impl FnOnce(&ID3D12GraphicsCommandList)) {
        // SAFETY: our list, allocator, queue, fence; the last run was waited for.
        unsafe {
            self.allocator.Reset().unwrap();
            self.list.Reset(&self.allocator, None).unwrap();
            record(&self.list);
            self.list.Close().unwrap();
            self.queue
                .ExecuteCommandLists(&[Some(self.list.cast().unwrap())]);
            self.value += 1;
            self.queue.Signal(&self.fence, self.value).unwrap();
            self.fence
                .SetEventOnCompletion(self.value, self.event)
                .unwrap();
            WaitForSingleObject(self.event, INFINITE);
        }
    }
}

fn compile(gpu: &Gpu, piece: usize) -> (ID3D12RootSignature, ID3D12PipelineState) {
    let source = crate::host::CARD_COMPARE.replace("65536u", &format!("{piece}u"));
    let mut code: Option<ID3DBlob> = None;
    // SAFETY: the source lives through the call; the blob's own bytes.
    unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            windows::core::s!("card compare"),
            None,
            None,
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
            0,
            0,
            &mut code,
            None,
        )
        .expect("the compare compiles");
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

/// A copy of `SIZE` bytes whose title memory starts `skew` bytes into a
/// piece: hashed whole, then bytes changed at `changes` (offsets in the
/// copy), then compared. The pieces flagged are those that hold a changed
/// byte, cut at multiples of `piece` of title memory.
fn flags(gpu: &mut Gpu, piece: usize, skew: usize, changes: &[usize]) -> Vec<u32> {
    const SIZE: usize = 1 << 20;
    let (root, pso) = compile(gpu, piece);
    let upload = gpu.buffer(D3D12_HEAP_TYPE_UPLOAD, SIZE as u64);
    let now = gpu.buffer(D3D12_HEAP_TYPE_DEFAULT, SIZE as u64);
    let pieces = (skew + SIZE).div_ceil(piece);
    let hashes = gpu.buffer(D3D12_HEAP_TYPE_DEFAULT, (pieces * 16) as u64);
    let differs = gpu.buffer(D3D12_HEAP_TYPE_DEFAULT, (pieces * 4) as u64);
    let back = gpu.buffer(D3D12_HEAP_TYPE_READBACK, (pieces * 4) as u64);
    let mut p = std::ptr::null_mut();
    // SAFETY: the upload buffer's own mapping, `SIZE` bytes.
    unsafe {
        upload.Map(0, None, Some(&mut p)).unwrap();
        for i in 0..SIZE {
            *(p as *mut u8).add(i) = (i * 13 + i / 977) as u8;
        }
    }
    let up = |list: &ID3D12GraphicsCommandList| unsafe {
        list.CopyBufferRegion(&now, 0, &upload, 0, SIZE as u64)
    };
    let pass = |compare: u32| {
        let (root, pso, now, hashes, differs) = (
            root.clone(),
            pso.clone(),
            now.clone(),
            hashes.clone(),
            differs.clone(),
        );
        move |list: &ID3D12GraphicsCommandList| unsafe {
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            let constants = [0u32, skew as u32, SIZE as u32, pieces as u32, 0, compare];
            list.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
            list.SetComputeRootShaderResourceView(1, now.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(2, hashes.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(3, differs.GetGPUVirtualAddress());
            let (x, y, z) = crate::host::card_compare_groups(pieces as u32);
            list.Dispatch(x, y, z);
        }
    };
    gpu.run(up);
    gpu.run(pass(0));
    for &at in changes {
        // SAFETY: inside the upload mapping.
        unsafe { *(p as *mut u8).add(at) ^= 0x5a };
    }
    gpu.run(up);
    gpu.run(pass(1));
    gpu.run(|list| unsafe { list.CopyBufferRegion(&back, 0, &differs, 0, (pieces * 4) as u64) });
    let mut r = std::ptr::null_mut();
    // SAFETY: the read-back buffer's mapping, a dword per piece.
    unsafe {
        back.Map(0, None, Some(&mut r)).unwrap();
        std::slice::from_raw_parts(r as *const u32, pieces).to_vec()
    }
}

#[test]
fn gpu_the_compare_flags_exactly_the_pieces_with_changed_bytes() {
    let Some(mut gpu) = Gpu::new() else {
        return;
    };
    for piece in [4096usize, 16 << 10, 64 << 10] {
        for skew in [0usize, 4096 + 16] {
            if skew >= piece {
                continue;
            }
            // The last byte of a piece, the first of the next, one in the
            // middle, the copy's first and last bytes.
            let edge = 3 * piece - skew;
            let changes = [
                0,
                edge - 1,
                edge + piece,
                9 * piece + 100 - skew,
                (1 << 20) - 1,
            ];
            let flagged: Vec<usize> = flags(&mut gpu, piece, skew, &changes)
                .iter()
                .enumerate()
                .filter(|f| *f.1 != 0)
                .map(|f| f.0)
                .collect();
            let mut want: Vec<usize> = changes.iter().map(|&at| (at + skew) / piece).collect();
            want.sort_unstable();
            want.dedup();
            assert_eq!(flagged, want, "piece {piece} skew {skew}");
        }
    }
}
