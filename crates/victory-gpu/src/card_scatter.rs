//! Many short runs of title bytes sent up to a copy in the card's memory
//! as one pass (`VICTORY_CARD_SCATTER`, on by default; `=0` sends each run
//! as a `CopyBufferRegion` of its own, as before).
//!
//! Why: a merge under flights (`Shadow::merge_under_writes`) must put only
//! the bytes the title changed into a copy shaders may be writing, so each
//! changed run went up on its own, and past 512 runs the flights were
//! settled instead. Since base17 the guards see title writes through other
//! addresses of the same pages (DirectStorage reads into a pool view also
//! mapped as the GPU heap), and such a write of ~11 pages of a 4-11 MB
//! copy differs in 1,100-16,000 runs: a settle once a frame, 88-92 ms of
//! waiting (run 119, `crate::stale_diag`). A `CopyBufferRegion` and a hash
//! dispatch per run would cost the card as much.
//!
//! The pass reads each run's bytes from the copy's CPU side (where the
//! merge just put them) and writes exactly those bytes into the card's
//! side: whole dwords as plain stores, the partial dwords at a run's ends
//! with an atomic and/or pair on disjoint masks, so two runs that share a
//! dword (and the shaders' bytes beside them) are left as they are. Runs
//! are cut at dword-aligned points into pieces of at most [`CUT`] bytes, one
//! thread each.

use std::collections::HashMap;

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

/// A copy's runs go as one pass when there are at least this many.
pub(crate) const LEAST: usize = 16;

/// The most bytes one thread copies.
const CUT: usize = 4096;

/// Changed runs a merge under flights may send before the flights are
/// settled instead, with the pass (`Shadow::merge_under_writes`).
pub(crate) const MOST_RUNS: usize = 1 << 20;

pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_SCATTER").is_none_or(|v| v != "0"))
}

pub(crate) const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=1, b0), SRV(t0), SRV(t1), UAV(u0)"
cbuffer Runs : register(b0) {
    uint count;
};
// The copy's CPU side, and (offset, bytes) per run.
ByteAddressBuffer from : register(t0);
ByteAddressBuffer runs : register(t1);
RWByteAddressBuffer to : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= count) return;
    uint2 r = runs.Load2(id.x * 8u);
    uint lo = r.x;
    uint hi = r.x + r.y;
    [loop]
    for (uint d = lo & ~3u; d < hi; d += 4u) {
        uint v = from.Load(d);
        uint a = max(lo, d) - d;
        uint b = min(hi, d + 4u) - d;
        if (a == 0u && b == 4u) {
            to.Store(d, v);
        } else {
            uint upper = b == 4u ? 0xFFFFFFFFu : ((1u << (b * 8u)) - 1u);
            uint m = upper & ~((1u << (a * 8u)) - 1u);
            to.InterlockedAnd(d, ~m);
            to.InterlockedOr(d, v & m);
        }
    }
}
"#;

/// `ranges` (offset, end) as the pass's pieces: (offset, bytes), cut at
/// dword-aligned points into pieces of at most [`CUT`] bytes.
pub(crate) fn pieces(ranges: &[(usize, usize)]) -> Vec<(u32, u32)> {
    let mut out = Vec::with_capacity(ranges.len());
    for &(a, b) in ranges {
        let mut at = a;
        while at < b {
            // The next cut: a multiple of 4, at most CUT bytes on.
            let end = if b - at > CUT { (at + CUT) & !3 } else { b };
            out.push((at as u32, (end - at) as u32));
            at = end;
        }
    }
    out
}

/// The pass's pipeline, and a table of pieces per list that records it
/// (a list is recorded again only after its last run finished, so its
/// table is free then too).
pub(crate) struct Scatter {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    tables: HashMap<usize, (ID3D12Resource, *mut u8, usize)>,
}

// SAFETY: free-threaded D3D12 objects; the mappings are written only by
// whoever holds the card work's lock.
unsafe impl Send for Scatter {}

impl Scatter {
    pub(crate) fn make(device: &ID3D12Device) -> windows::core::Result<Scatter> {
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        use windows::Win32::Graphics::Direct3D::ID3DBlob;
        let mut code: Option<ID3DBlob> = None;
        // SAFETY: the source and names live through the call; the out
        // pointer is ours.
        unsafe {
            D3DCompile(
                SOURCE.as_ptr().cast(),
                SOURCE.len(),
                windows::core::s!("card scatter"),
                None,
                None,
                windows::core::s!("main"),
                windows::core::s!("cs_5_1"),
                0,
                0,
                &mut code,
                None,
            )?;
        }
        let code = code.ok_or_else(windows::core::Error::empty)?;
        // SAFETY: the blob's own bytes; the root signature is inside the
        // shader.
        unsafe {
            let bytes = std::slice::from_raw_parts(
                code.GetBufferPointer().cast::<u8>(),
                code.GetBufferSize(),
            );
            let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes)?;
            let pso: ID3D12PipelineState =
                device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: bytes.as_ptr().cast(),
                        BytecodeLength: bytes.len(),
                    },
                    ..Default::default()
                })?;
            Ok(Scatter {
                root,
                pso,
                tables: HashMap::new(),
            })
        }
    }

    /// Writes `copies` (per copy: its card side, its CPU side, the pieces)
    /// into `list`'s table and records one pass per copy. The card sides
    /// must be in the common state (as buffers are at a list's start); they
    /// are left in the state for shader reads. False if the table could not
    /// be had (nothing recorded: the caller sends the runs as copies).
    ///
    /// # Safety
    /// `list` is being recorded and its last run finished; the buffers live
    /// until it has run, and the pieces lie in them.
    pub(crate) unsafe fn record(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        copies: &[(&ID3D12Resource, &ID3D12Resource, Vec<(u32, u32)>)],
        upload: impl FnOnce(u64) -> Option<(ID3D12Resource, *mut u8)>,
    ) -> bool {
        let need: usize = copies.iter().map(|(_, _, p)| p.len() * 8).sum();
        if need == 0 {
            return true;
        }
        let key = list.as_raw() as usize;
        if self.tables.get(&key).is_none_or(|t| t.2 < need) {
            let size = need.next_power_of_two().max(64 << 10);
            let Some((buffer, data)) = upload(size as u64) else {
                return false;
            };
            self.tables.insert(key, (buffer, data, size));
        }
        let (table, data, _) = &self.tables[&key];
        // SAFETY: (the caller's) the table is not in use by the card.
        unsafe {
            let mut at = 0usize;
            list.SetComputeRootSignature(&self.root);
            list.SetPipelineState(&self.pso);
            for (card, cpu, pieces) in copies {
                let words =
                    std::slice::from_raw_parts_mut(data.add(at).cast::<u32>(), pieces.len() * 2);
                for (i, &(o, n)) in pieces.iter().enumerate() {
                    words[i * 2] = o;
                    words[i * 2 + 1] = n;
                }
                let count = pieces.len() as u32;
                list.SetComputeRoot32BitConstants(0, 1, (&raw const count).cast(), 0);
                list.SetComputeRootShaderResourceView(1, cpu.GetGPUVirtualAddress());
                list.SetComputeRootShaderResourceView(2, table.GetGPUVirtualAddress() + at as u64);
                list.SetComputeRootUnorderedAccessView(3, card.GetGPUVirtualAddress());
                // At most 65,535 groups a dispatch.
                let mut first = 0u32;
                while first < count {
                    let n = (count - first).min(65535 * 64);
                    if first > 0 {
                        // The rest: the table from `first` on.
                        let left = count - first;
                        list.SetComputeRoot32BitConstants(0, 1, (&raw const left).cast(), 0);
                        list.SetComputeRootShaderResourceView(
                            2,
                            table.GetGPUVirtualAddress() + (at + first as usize * 8) as u64,
                        );
                    }
                    list.Dispatch(n.div_ceil(64), 1, 1);
                    first += n;
                }
                list.ResourceBarrier(&[crate::host::transition(
                    card,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                )]);
                at += pieces.len() * 8;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::pieces;

    /// Every byte of every run once, nothing else; cuts at multiples of 4
    /// and at most `CUT` bytes a piece.
    #[test]
    fn pieces_cover_the_runs_exactly() {
        let runs = [(3, 5), (10, 10), (100, 100 + 9000), (20001, 20001 + 4097)];
        let p = pieces(&runs);
        let mut covered = vec![0u8; 30000];
        for &(o, n) in &p {
            assert!(n as usize <= super::CUT && n > 0);
            for b in o..o + n {
                covered[b as usize] += 1;
            }
        }
        for (i, &c) in covered.iter().enumerate() {
            let inside = runs.iter().any(|&(a, b)| a <= i && i < b);
            assert_eq!(c, u8::from(inside), "byte {i}");
        }
        // Cuts inside a run fall on dword boundaries.
        for w in p.windows(2) {
            let end = w[0].0 + w[0].1;
            if end == w[1].0 {
                assert_eq!(end % 4, 0);
            }
        }
    }
}
