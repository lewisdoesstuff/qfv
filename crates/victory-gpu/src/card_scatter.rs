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

/// The masked pass (`crate::merge_mask`): per page an entry (offset, bytes,
/// where its mask starts in `masks`, a pad), one thread per dword of the
/// page (the y dimension is the page). A dword whose four bytes are masked
/// is stored; one partly masked is changed with an atomic and/or pair on
/// its masked bytes alone, so the shaders' bytes beside them stay.
pub(crate) const MASKED_SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=1, b0), SRV(t0), SRV(t1), SRV(t2), UAV(u0)"
cbuffer Pages : register(b0) {
    uint count;
};
ByteAddressBuffer from : register(t0);
ByteAddressBuffer pages : register(t1);
ByteAddressBuffer masks : register(t2);
RWByteAddressBuffer to : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.y >= count) return;
    uint3 p = pages.Load3(id.y * 16u);
    uint at = p.x;
    uint hi = p.x + p.y;
    uint d = (at & ~3u) + id.x * 4u;
    if (d >= hi) return;
    uint m = 0u;
    [unroll]
    for (uint k = 0u; k < 4u; k++) {
        uint b = d + k;
        if (b >= at && b < hi) {
            uint i = b - at;
            uint w = masks.Load(p.z + (i >> 5u) * 4u);
            if ((w >> (i & 31u)) & 1u) {
                m |= 0xFFu << (k * 8u);
            }
        }
    }
    if (m == 0u) return;
    uint v = from.Load(d);
    if (m == 0xFFFFFFFFu) {
        to.Store(d, v);
    } else {
        to.InterlockedAnd(d, ~m);
        to.InterlockedOr(d, v & m);
    }
}
"#;

/// Threads (dwords) a masked page needs at most: 64 KiB, unaligned.
const MASKED_THREADS: u32 = (64 << 10) / 4 + 2;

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
    /// The masked pass, and its tables (page entries, then masks) per list.
    masked: (ID3D12RootSignature, ID3D12PipelineState),
    mask_tables: HashMap<usize, (ID3D12Resource, *mut u8, usize)>,
}

/// A compute pipeline from HLSL with its root signature inside.
pub(crate) fn compute(
    device: &ID3D12Device,
    source: &str,
    name: windows::core::PCSTR,
) -> windows::core::Result<(ID3D12RootSignature, ID3D12PipelineState)> {
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    let mut code: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; the out pointer
    // is ours.
    unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            name,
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
    // SAFETY: the blob's own bytes; the root signature is inside the shader.
    unsafe {
        let bytes =
            std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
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
        Ok((root, pso))
    }
}

// SAFETY: free-threaded D3D12 objects; the mappings are written only by
// whoever holds the card work's lock.
unsafe impl Send for Scatter {}

impl Scatter {
    pub(crate) fn make(device: &ID3D12Device) -> windows::core::Result<Scatter> {
        let (root, pso) = compute(device, SOURCE, windows::core::s!("card scatter"))?;
        let masked = compute(
            device,
            MASKED_SOURCE,
            windows::core::s!("card masked pages"),
        )?;
        Ok(Scatter {
            root,
            pso,
            tables: HashMap::new(),
            masked,
            mask_tables: HashMap::new(),
        })
    }

    /// Writes `copies` (per copy: its card side, its CPU side, the pieces,
    /// the masked pages) into `list`'s tables and records the passes per
    /// copy. The card sides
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
        copies: &[(
            &ID3D12Resource,
            &ID3D12Resource,
            Vec<(u32, u32)>,
            &[crate::merge_mask::Masked],
        )],
        mut upload: impl FnMut(u64) -> Option<(ID3D12Resource, *mut u8)>,
    ) -> bool {
        let need: usize = copies.iter().map(|c| c.2.len() * 8).sum();
        let need_masked: usize = copies
            .iter()
            .flat_map(|c| c.3.iter())
            .map(|m| 16 + m.bits.len() * 8)
            .sum();
        if need == 0 && need_masked == 0 {
            return true;
        }
        let key = list.as_raw() as usize;
        for (tables, need) in [
            (&mut self.tables, need),
            (&mut self.mask_tables, need_masked),
        ] {
            if need > 0 && tables.get(&key).is_none_or(|t| t.2 < need) {
                let size = need.next_power_of_two().max(64 << 10);
                let Some((buffer, data)) = upload(size as u64) else {
                    return false;
                };
                tables.insert(key, (buffer, data, size));
            }
        }
        let empty = (None, std::ptr::null_mut(), 0);
        let (table, data, _) = self
            .tables
            .get(&key)
            .map_or(empty.clone(), |t| (Some(t.0.clone()), t.1, t.2));
        let (mask_table, mask_data, _) = self
            .mask_tables
            .get(&key)
            .map_or(empty, |t| (Some(t.0.clone()), t.1, t.2));
        // SAFETY: (the caller's) the table is not in use by the card.
        unsafe {
            let mut at = 0usize;
            let mut mask_at = 0usize;
            for (card, cpu, pieces, masked) in copies {
                if !pieces.is_empty()
                    && let Some(table) = &table
                {
                    list.SetComputeRootSignature(&self.root);
                    list.SetPipelineState(&self.pso);
                    let words = std::slice::from_raw_parts_mut(
                        data.add(at).cast::<u32>(),
                        pieces.len() * 2,
                    );
                    for (i, &(o, n)) in pieces.iter().enumerate() {
                        words[i * 2] = o;
                        words[i * 2 + 1] = n;
                    }
                    let count = pieces.len() as u32;
                    list.SetComputeRoot32BitConstants(0, 1, (&raw const count).cast(), 0);
                    list.SetComputeRootShaderResourceView(1, cpu.GetGPUVirtualAddress());
                    list.SetComputeRootShaderResourceView(
                        2,
                        table.GetGPUVirtualAddress() + at as u64,
                    );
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
                    at += pieces.len() * 8;
                }
                if !masked.is_empty()
                    && let Some(mask_table) = &mask_table
                {
                    if !pieces.is_empty() {
                        list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                                    pResource: std::mem::transmute_copy(*card),
                                }),
                            },
                        }]);
                    }
                    list.SetComputeRootSignature(&self.masked.0);
                    list.SetPipelineState(&self.masked.1);
                    // Page entries, then the masks they point at.
                    let entries = mask_at;
                    let mut bits_at = entries + masked.len() * 16;
                    for (i, m) in masked.iter().enumerate() {
                        let e = mask_data.add(entries + i * 16).cast::<u32>();
                        *e = m.at as u32;
                        *e.add(1) = m.len as u32;
                        *e.add(2) = bits_at as u32;
                        *e.add(3) = 0;
                        std::ptr::copy_nonoverlapping(
                            m.bits.as_ptr().cast::<u8>(),
                            mask_data.add(bits_at),
                            m.bits.len() * 8,
                        );
                        bits_at += m.bits.len() * 8;
                    }
                    let base = mask_table.GetGPUVirtualAddress();
                    list.SetComputeRootShaderResourceView(1, cpu.GetGPUVirtualAddress());
                    list.SetComputeRootShaderResourceView(2, base + entries as u64);
                    // The masks' offsets are from the table's start.
                    list.SetComputeRootShaderResourceView(3, base);
                    list.SetComputeRootUnorderedAccessView(4, card.GetGPUVirtualAddress());
                    let mut first = 0usize;
                    while first < masked.len() {
                        let n = (masked.len() - first).min(65535);
                        let count = n as u32;
                        list.SetComputeRoot32BitConstants(0, 1, (&raw const count).cast(), 0);
                        list.SetComputeRootShaderResourceView(
                            2,
                            base + (entries + first * 16) as u64,
                        );
                        list.Dispatch(MASKED_THREADS.div_ceil(64), count, 1);
                        first += n;
                    }
                    mask_at = bits_at;
                }
                list.ResourceBarrier(&[crate::host::transition(
                    card,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                )]);
            }
        }
        let _ = data;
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
