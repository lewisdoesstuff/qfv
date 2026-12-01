//! Indirect execution's arguments, bounded before the GPU reads them. The
//! title's own compute passes write most of them; a pass we drop or
//! translate wrongly leaves whatever the memory held, and a draw of four
//! billion vertices or a dispatch past the host's limits runs until the
//! host resets the display driver. So active records are copied and clamped
//! on the GPU into a device-local scratch buffer, just before execution, by a
//! compute shader of ours (HLSL compiled by the system's compiler; a 5.1
//! shader with its root signature inside), leaving the title's argument and
//! count buffers untouched.
//!
//! The scratch buffer is left readable as indirect arguments after a clamp
//! and stays so until the next clamp into it, which moves it straight back
//! to unordered access; it goes back to the common state once, when the
//! list closes. The executions that read it record no barrier of their
//! own, so draws that read records clamped together (`crate::draw`'s
//! windows) follow each other with nothing between them. Before, each
//! execution was followed by a move of the scratch buffer back to the
//! common state, which drivers may treat as a full wait.
//!
//! When a count buffer is given, threads at or past `min(max, count)` return
//! immediately without charging the list's budget or reading uninitialized
//! tail slots. Each list has a budget (2^27 vertex instances or threads,
//! groups counted as 64 threads, mesh groups as 128): active records past it
//! run empty, saturating without 32-bit wraparound so a list of thousands of
//! garbage records cannot run for seconds either.
//!
//! shortcut: the bounds (2^24 vertices, 2^26 vertex instances, 65,535
//! groups per dimension and 2^20 per dispatch, one-dimensional mesh
//! dispatches, the budget) cut legitimate work beyond them; raise them if
//! the title needs more.

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::s;

use crate::host::{HostList, host, transition};

const SOURCE: &str = r#"
#ifdef BATCH
// Many executions' records in one dispatch (`crate::indirect_hoist`'s
// batches): a group per row of a table, eight words a row (kind, stride,
// records, args_offset, has_count, count_offset, the records' offset in
// the destination, the row's first record). All rows of a dispatch read
// the same source and count buffers. Bit 3 of has_count (bit 2 is kept
// clear for other uses of the word): after the
// records (at their end, rounded up to 16 bytes), the row's one group
// stores how many records run, up to the last that is not empty: the
// execution's count, so an empty draw is skipped.
#define RS "RootConstants(num32BitConstants=1, b0), SRV(t0), SRV(t1), UAV(u0), UAV(u1), UAV(u2), SRV(t2)"
cbuffer Batch : register(b0) {
    uint first_row;
};
ByteAddressBuffer rows : register(t2);
static uint kind;
static uint stride;
static uint records;
static uint args_offset;
static uint has_count;
static uint count_offset;
static uint note;
static uint dst_offset;
groupshared uint last_nonempty;
#else
#define RS "RootConstants(num32BitConstants=7, b0), SRV(t0), SRV(t1), UAV(u0), UAV(u1), UAV(u2)"
static const uint dst_offset = 0;
cbuffer Record : register(b0) {
    uint kind;
    uint stride;
    uint records;
    uint args_offset;
    // Bit 0: a count buffer bounds the records. Bit 1: the records are a
    // window clamped ahead of their draws: one that asks for more than can
    // run is left empty and costs nothing. Bit 2: the records are gathered
    // (`gather`): record i lies in the source where word i of the table
    // behind `count_buf` says (from `count_offset` on), and goes to slot i.
    uint has_count;
    uint count_offset;
    // Dispatches: the program's slot in the notes (`indirect_split`), or
    // ~0 for none.
    uint note;
};
#endif
ByteAddressBuffer src_args : register(t0);
ByteAddressBuffer count_buf : register(t1);
RWByteAddressBuffer dst_args : register(u0);
// The list's work so far (vertex instances, threads): past the budget,
// records run empty.
RWByteAddressBuffer budget : register(u1);
// Per program (`note`): the widest x asked for, and the records that asked
// for more than one dispatch runs.
RWByteAddressBuffer notes : register(u2);
static const uint BUDGET = 1u << 27;
// The vertices or indices an instance from which a draw record runs empty.
static const uint MOST_DRAW = 1u << 23;
// Groups of one dispatch; more run empty.
static const uint GROUPS = 1u << 20;
// Kind 3, a dispatch split in parts (`indirect_split`): each record becomes
// PARTS records of (first group in x, groups in x, y, z), 16 bytes apart.
static const uint PARTS = 4u;
static const uint MOST = 65535u;
// Each group charges the budget once: the costs of its records go here,
// one thread charges their sum, saturating as each record would in lane
// order, and every thread then reads whether its own record fitted. A
// compare and swap per record, 64 threads racing for one word, cost a
// round for each record of a window, and in memory the CPU maps (where the
// budget was, and is with VICTORY_INDIRECT_CARD_BUDGET=0) every atomic
// crosses the bus on a card of its own.
groupshared uint costs[64];
groupshared uint fits[64];
groupshared uint largest_asked;
groupshared uint all_asked;
// Dispatches (kinds 2 and 3), noted once a group as the mesh words are:
// the widest x a record asked for and the records over 65,535 in x, for
// the budget's diagnostic words (records that look written) and for the
// program's notes (every record).
groupshared uint widest_x;
groupshared uint wide_records;
groupshared uint note_widest;
groupshared uint note_wide;
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint gi : SV_GroupIndex) {
#ifdef BATCH
    uint row_at = (first_row + gid.x) * 32u;
    uint4 r0 = rows.Load4(row_at);
    uint4 r1 = rows.Load4(row_at + 16u);
    kind = r0.x;
    stride = r0.y;
    records = r0.z;
    args_offset = r0.w;
    has_count = r1.x;
    count_offset = r1.y;
    dst_offset = r1.z;
    note = 0xffffffffu;
    uint idx = r1.w + gi;
#else
    uint idx = id.x;
#endif
    uint eff_count = records;
    bool ahead = (has_count & 2u) != 0;
    if ((has_count & 1u) != 0) {
        eff_count = min(eff_count, count_buf.Load(count_offset));
    }
    // Threads past the records take part in the group's charge (cost 0)
    // and store nothing; split records (kind 3) go out without the count
    // buffer, so those past the count are stored empty (below).
    bool active = idx < eff_count;
    uint src_at = args_offset + idx * stride;
    // (A branch, not a select: without the bit the view behind `count_buf`
    // is a count of four bytes, or the source itself, and is not read here.)
    [branch]
    if ((has_count & 4u) != 0) {
        src_at = count_buf.Load(count_offset + idx * 4u);
    }
    uint dst_at = dst_offset + (kind == 3 ? idx * PARTS * 16u : idx * stride);
    uint cost = 0;
    uint asked = 0;
    // Dispatches: the x a record asked for, and whether it looks written.
    uint want_x = 0;
    bool looks_written = false;
    uint2 draw_counts = uint2(0, 0);
    uint3 groups = uint3(0, 0, 0);
    if (gi == 0) {
        largest_asked = 0;
        all_asked = 0;
        widest_x = 0;
        wide_records = 0;
        note_widest = 0;
        note_wide = 0;
#ifdef BATCH
        last_nonempty = 0;
#endif
    }
    if (active && kind <= 1) {
        // Draws: vertex or index count, then instances.
        uint2 want = src_args.Load2(src_at);
        if (ahead && (want.x > (1u << 24) || want.y > (1u << 24))) {
            want = uint2(0, 0);
        }
        uint count = min(want.x, 1u << 24);
        uint instances = min(want.y, (1u << 26) / max(count, 1u));
        cost = count * instances;
        // A record that asks for MOST_DRAW vertices or indices an instance
        // or more is no draw of the title's (no mesh of a console title has
        // 2.8 million triangles): it runs empty and charges nothing. Run
        // 206's window check found one list with 90 draws of 2^24 vertices
        // and one instance each. Clamped one draw at a time, the list's
        // budget lets eight of them run (2^27 in all) and empties the other
        // 82; served from a window, whose records are charged once however
        // often they are drawn, all 90 ran: 1.5 thousand million vertices
        // in one list, with windows on in the runs that lost the device
        // (201, 204).
        if (count >= MOST_DRAW) {
            count = 0;
            instances = 0;
            cost = 0;
        }
        draw_counts = uint2(count, instances);
    } else if (active && (kind == 2 || kind == 3)) {
        uint3 want = src_args.Load3(src_at);
        want_x = want.x;
        looks_written = want.x <= (1u << 24) && want.y <= 64u && want.z <= 64u;
        uint widest = kind == 3 ? PARTS * MOST : MOST;
        uint3 g = min(want, uint3(widest, MOST, MOST));
        // x * y fits 32 bits once x is at most GROUPS / y.
        if (g.y != 0 && g.z != 0 && (g.x > GROUPS / g.y || g.x * g.y > GROUPS / g.z)) {
            g = uint3(0, 0, 0);
        }
        cost = g.x * g.y * g.z * 64u;
        groups = g;
    } else if (active) {
        // Mesh dispatches: the console's are one-dimensional.
        uint3 g = src_args.Load3(src_at);
        // Ahead of its draw, a record over the most a dispatch runs is a
        // slot the title has not filled (the title leaves all
        // ones there): empty, and not counted below either.
        if (ahead && g.x > 65535u) {
            g = uint3(0, 0, 0);
        }
#ifdef ZERO_GARBAGE
        // Any record over the most a mesh dispatch runs, ahead of its draw
        // or not, is one the title has not written: empty.
        if (any(g > uint3(65535u, 1u, 1u))) {
            g = uint3(0, 0, 0);
        }
#endif
        asked = g.x;
        g = uint3(min(g.x, 65535u), min(g.y, 1u), min(g.z, 1u));
        cost = g.x * g.y * g.z * 128u;
        groups = g;
    }
    costs[gi] = cost;
    GroupMemoryBarrierWithGroupSync();
    if (active && kind > 3) {
        // Diagnostics, in the budget buffer's next words (below): the
        // largest group count a mesh record asked for, and the groups
        // asked in all.
        uint was;
        InterlockedMax(largest_asked, asked, was);
        InterlockedAdd(all_asked, min(asked, 1u << 24), was);
    }
    if (active && (kind == 2 || kind == 3)) {
        // The largest x a compute record asked for, and whether it asked
        // for more groups in x than one dispatch runs (cut to 65,535
        // unless split, kind 3). For the budget's words, not the garbage of
        // a slot nothing wrote; the program's notes (`indirect_split`, to
        // name it) take every record.
        uint was;
        if (looks_written) {
            InterlockedMax(widest_x, want_x, was);
            if (want_x > MOST) {
                InterlockedAdd(wide_records, 1u, was);
            }
        }
        InterlockedMax(note_widest, want_x, was);
        if (want_x > MOST) {
            InterlockedAdd(note_wide, 1u, was);
        }
    }
    // The group's own records: none for a group past a count buffer's
    // count (an execution may ask for thousands and count a few), which
    // touches the budget not at all, as its threads did not before.
    uint first = idx - gi;
    uint n = eff_count > first ? min(64u, eff_count - first) : 0u;
    if (gi == 0 && n > 0) {
        // What the records charge, from `before` on, in lane order: a
        // record that does not fit whole runs empty and takes the rest.
        // Only the group's own records are walked (one, clamped alone).
        uint before;
        budget.InterlockedOr(0, 0, before);
        [allow_uav_condition]
        while (before < BUDGET) {
            uint next = before;
            for (uint j = 0; j < n; j++) {
                uint c = costs[j];
                if (c > 0 && next < BUDGET) {
                    next = (BUDGET - next <= c) ? BUDGET : (next + c);
                }
            }
            if (next == before) break;
            uint prev;
            budget.InterlockedCompareExchange(0, before, next, prev);
            if (prev == before) break;
            before = prev;
        }
        uint at = before;
        for (uint k = 0; k < n; k++) {
            uint c = costs[k];
            uint fit = 1;
            if (c > 0) {
                fit = (at < BUDGET && BUDGET - at >= c) ? 1u : 0u;
                at = (at >= BUDGET || BUDGET - at <= c) ? BUDGET : (at + c);
            }
            fits[k] = fit;
        }
    }
    GroupMemoryBarrierWithGroupSync();
#ifdef BATCH
    // The execution's count: up to its last record that runs anything.
    if ((has_count & 8u) != 0 && active && fits[gi] != 0) {
        bool runs = kind <= 1
            ? (draw_counts.x > 0 && draw_counts.y > 0)
            : (groups.x > 0 && groups.y > 0 && groups.z > 0);
        if (runs) {
            uint was;
            InterlockedMax(last_nonempty, idx + 1u, was);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (gi == 0 && (has_count & 8u) != 0) {
        dst_args.Store((dst_offset + records * stride + 15u) & ~15u, last_nonempty);
    }
#endif
    if (gi == 0 && kind > 3 && n > 0) {
        uint was;
        budget.InterlockedMax(4, largest_asked, was);
        budget.InterlockedAdd(8, all_asked, was);
    }
    if (gi == 0 && (kind == 2 || kind == 3) && n > 0) {
        // The dispatch words after the mesh ones, and the program's notes.
        uint was;
        budget.InterlockedMax(12, widest_x, was);
        if (wide_records > 0) {
            budget.InterlockedAdd(16, wide_records, was);
        }
        if (note != 0xffffffffu) {
            notes.InterlockedMax(note * 8u, note_widest, was);
            if (note_wide > 0) {
                notes.InterlockedAdd(note * 8u + 4u, note_wide, was);
            }
        }
    }
    if (!active) {
        if (kind == 3 && idx < records) {
            for (uint k = 0; k < PARTS; k++) {
                dst_args.Store4(dst_at + k * 16u, uint4(k * MOST, 0, 0, 0));
            }
        }
        return;
    }
    bool over = fits[gi] == 0;
    if (kind <= 1) {
        if (over) {
            draw_counts = uint2(0, 0);
        }
        dst_args.Store2(dst_at, draw_counts);
        for (uint off = 8; off < stride; off += 4) {
            dst_args.Store(dst_at + off, src_args.Load(src_at + off));
        }
    } else {
        if (over) {
            groups = uint3(0, 0, 0);
        }
        if (kind == 3) {
            for (uint k = 0; k < PARTS; k++) {
                uint part_first = k * MOST;
                uint x = groups.x > part_first ? min(MOST, groups.x - part_first) : 0u;
                dst_args.Store4(dst_at + k * 16u, uint4(part_first, x, groups.y, groups.z));
            }
            return;
        }
        dst_args.Store3(dst_at, groups);
        for (uint off = 12; off < stride; off += 4) {
            dst_args.Store(dst_at + off, src_args.Load(src_at + off));
        }
    }
}
"#;

struct Clamp {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Clamp {}
// SAFETY: as above.
unsafe impl Sync for Clamp {}

fn clamp() -> Option<&'static Clamp> {
    static CLAMP: std::sync::OnceLock<Option<Clamp>> = std::sync::OnceLock::new();
    CLAMP
        .get_or_init(|| match make() {
            Ok(c) => Some(c),
            Err(e) => {
                tracing::warn!(error = %e, "no argument clamp: indirect execution dropped");
                None
            }
        })
        .as_ref()
}

fn make() -> windows::core::Result<Clamp> {
    let device = &host().ok_or_else(windows::core::Error::empty)?.device;
    make_for(device)
}

fn make_for(device: &ID3D12Device) -> windows::core::Result<Clamp> {
    if zero_garbage() {
        return make_from(
            device,
            &format!(
                "#define ZERO_GARBAGE 1
{SOURCE}"
            ),
        );
    }
    make_from(device, SOURCE)
}

/// Whether every mesh record over the most a dispatch runs (x over 65,535,
/// or y or z over 1) is made empty, not only those ahead of their draw
/// (`VICTORY_INDIRECT_ZERO_GARBAGE=1`; off by default). An unwritten slot
/// holds all ones, which the clamp otherwise cuts to 65,535 groups and
/// runs. After M1LK e2825136 (from ApexIV 1acecac, upstream #1799), its
/// zeroing only: our budget already gives a record that does not fit
/// nothing. A hang lead: 388/401/402 died on one mesh-pass list that never
/// finished (hangs-2026-11-26.md).
fn zero_garbage() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_INDIRECT_ZERO_GARBAGE").is_some_and(|v| v == "1");
        if on {
            tracing::info!("the indirect clamp makes every oversized mesh record empty (VICTORY_INDIRECT_ZERO_GARBAGE=1)");
        }
        on
    })
}

/// The clamp compiled from `source` (ours, or in the benchmark the one it
/// replaced).
fn make_from(device: &ID3D12Device, source: &str) -> windows::core::Result<Clamp> {
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; out pointers ours.
    let compiled = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            s!("clamp"),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = compiled {
        if let Some(errors) = errors {
            // SAFETY: the blob's own bytes.
            let text = unsafe {
                std::slice::from_raw_parts(
                    errors.GetBufferPointer().cast::<u8>(),
                    errors.GetBufferSize(),
                )
            };
            tracing::warn!("argument clamp: {}", String::from_utf8_lossy(text));
        }
        return Err(e);
    }
    let code = code.ok_or_else(windows::core::Error::empty)?;
    // SAFETY: the blob's own bytes; the root signature is inside the shader.
    unsafe {
        let bytes =
            std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
        let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes)?;
        let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: bytes.as_ptr().cast(),
                BytecodeLength: bytes.len(),
            },
            ..Default::default()
        })?;
        Ok(Clamp { root, pso })
    }
}

/// Minimum record byte stride for a supported PC indirect argument `kind`.
fn min_stride(kind: u32) -> Option<u32> {
    match kind {
        0 => Some(16),
        1 => Some(20),
        2 | 3 | 10 => Some(12),
        _ => None,
    }
}

/// Bytes of clamped records in the scratch buffer: the source's stride, or
/// for a split dispatch (kind 3) [`crate::indirect_split::PARTS`] records
/// of 16 bytes per source record.
pub(crate) fn scratch_bytes(kind: u32, stride: u32, records: u32) -> u64 {
    if kind == 3 {
        u64::from(records) * u64::from(crate::indirect_split::PARTS) * 16
    } else {
        u64::from(stride) * u64::from(records)
    }
}

/// Validates record alignment and returns the scratch byte size `stride * records`.
fn validate_layout(
    (kind, stride, records): (u32, u32, u32),
    src_offset: u64,
    count_offset: Option<u64>,
) -> Option<u64> {
    let min = min_stride(kind)?;
    if stride < min || !stride.is_multiple_of(4) || !src_offset.is_multiple_of(4) {
        return None;
    }
    if count_offset.is_some_and(|off| !off.is_multiple_of(4)) {
        return None;
    }
    let bytes = u64::from(stride).checked_mul(u64::from(records))?;
    (bytes <= u64::from(u32::MAX)).then_some(bytes)
}

/// Records, in `list`, the non-destructive clamp of up to `records` records of
/// `kind` (PC argument numbering) `stride` bytes apart from `src` (and bounded
/// by the 32-bit count in `count` when given) into a device-local scratch
/// buffer, at offset `0`. The scratch buffer is left in `INDIRECT_ARGUMENT`
/// until the next clamp into it: executions read it with no barrier of
/// their own. Replaces the list's compute root signature and pipeline
/// (callers bind theirs after). `None` if the clamp or alignment is not
/// available.
pub(crate) fn bound(
    list: &HostList,
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    spec: (u32, u32, u32),
) -> Option<(ID3D12Resource, u64)> {
    let bytes = validate_layout(spec, src.1, count.map(|(_, off)| off))?;
    let (c, budget) = (clamp()?, list.budget()?);
    clamp_placed(list, c, bytes, budget, src, count, spec, false, None)
}

/// [`bound`] for dispatches (`stride`, `records`): `split`, each record as
/// [`crate::indirect_split::PARTS`] records of (first group in x, x, y, z)
/// for a command signature that sets the program's first group, and run
/// without the count buffer (records past the count run empty); `note`, the
/// address of the notes and the program's slot in them
/// ([`crate::indirect_split`]).
pub(crate) fn bound_dispatch(
    list: &HostList,
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    (stride, records): (u32, u32),
    split: bool,
    note: Option<(u64, u32)>,
) -> Option<(ID3D12Resource, u64)> {
    let kind = if split { 3 } else { 2 };
    validate_layout((kind, stride, records), src.1, count.map(|(_, off)| off))?;
    let bytes = scratch_bytes(kind, stride, records);
    let (c, budget) = (clamp()?, list.budget()?);
    let spec = (kind, stride, records);
    clamp_placed(list, c, bytes, budget, src, count, spec, false, note)
}

/// [`bound`] for a window of records clamped ahead of the draws that will
/// read them (`crate::draw`'s windows; no count buffer). The records past
/// the ones the title filled are whatever the buffer holds, and each
/// record clamped charges the list's budget when it is clamped: a slot of
/// all ones, clamped to the most a mesh dispatch runs (65,535 groups),
/// charged a sixteenth of the budget, so sixteen of them emptied every
/// draw of the list after them (run 93: "the largest group count asked for
/// 4294967295", 43 to 153 such records a frame). Here a record that asks
/// for more than can run is left empty and charges nothing; a record
/// clamped alone is clamped and charged as before.
pub(crate) fn bound_ahead(
    list: &HostList,
    src: (&ID3D12Resource, u64),
    spec: (u32, u32, u32),
) -> Option<(ID3D12Resource, u64)> {
    let bytes = validate_layout(spec, src.1, None)?;
    let (c, budget) = (clamp()?, list.budget()?);
    clamp_placed(list, c, bytes, budget, src, None, spec, true, None)
}

/// The clamp of `bytes` of records into the list's scratch buffer: at its
/// start as before, or with `VICTORY_CLAMP_RING` at the recording's next
/// free stretch ([`crate::clamp_ring`]). The buffer and the offset the
/// clamped records start at.
#[allow(clippy::too_many_arguments)]
fn clamp_placed(
    list: &HostList,
    c: &Clamp,
    bytes: u64,
    budget: u64,
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    spec: (u32, u32, u32),
    ahead: bool,
    note: Option<(u64, u32)>,
) -> Option<(ID3D12Resource, u64)> {
    #[cfg(windows)]
    if crate::clamp_ring::active(list) {
        let (dst, at) = crate::clamp_ring::place(list, bytes)?;
        if !record_clamp_ring(
            c,
            &list.list,
            (&dst, at, bytes),
            budget,
            src,
            count,
            spec,
            ahead,
            note,
        ) {
            return None;
        }
        // `VICTORY_CLAMP_NO_WAIT` with `VICTORY_INDIRECT_WINDOW_CHECK=1`
        // (diagnostics): one clamp in 16 is clamped again after a wait for
        // every earlier shader write and compared ("window check" counts):
        // a record that differs was read before the title had written it.
        #[cfg(feature = "diagnostics")]
        if crate::toggled!("VICTORY_CLAMP_NO_WAIT", on) && window_check() {
            static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            // Split dispatches (kind 3) lay records out otherwise: not checked.
            if spec.0 != 3 && N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 16 == 0 {
                // SAFETY: an open list.
                unsafe { list.list.ResourceBarrier(&[uav_barrier()]) };
                check_hit(list, src, (spec.0, spec.1), &dst, at);
            }
        }
        return Some((dst, at));
    }
    let dst = list.indirect_scratch(bytes)?;
    clamp_into(list, c, &dst, budget, src, count, spec, ahead, note).then_some((dst, 0))
}

/// [`record_clamp_as`] into a stretch of its own at `at` (`bytes` long) of
/// `dst`: the wait for the title's earlier shader writes before it, as
/// there, but no state change of `dst`, and after it one buffer barrier
/// from the clamp's writes to indirect reads ([`crate::clamp_ring`]).
#[cfg(windows)]
#[allow(clippy::too_many_arguments)]
fn record_clamp_ring(
    c: &Clamp,
    l: &ID3D12GraphicsCommandList,
    (dst, at, bytes): (&ID3D12Resource, u64, u64),
    budget: u64,
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    (kind, stride, records): (u32, u32, u32),
    ahead: bool,
    note: Option<(u64, u32)>,
) -> bool {
    // SAFETY: a live D3D12 buffer resource.
    let dst_gpu = unsafe { dst.GetGPUVirtualAddress() } + at;
    let Some((constants, src_gpu, count_gpu)) = clamp_constants(
        dst_gpu,
        budget,
        src,
        count,
        (kind, stride, records),
        ahead,
        note,
    ) else {
        return false;
    };
    let notes = note.map_or(budget, |n| n.0);
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::IndirectBounded, 1);
    // SAFETY: an open list; our root signature and pipeline; live source,
    // count, scratch and budget buffers. The stretch at `at` is written by
    // no other clamp of this recording.
    unsafe {
        // Earlier shader writes (the title's argument and count passes) first,
        // only with `VICTORY_CLAMP_NO_WAIT=0`. By default (since base30, run
        // 517: GPU queued -3.5 ms a frame in mission1, no stale record in the
        // window check) left out: the title's own last wait already made its
        // arguments final, and it has none of its own before the execution.
        // The wait after the clamp stays (the budget's order).
        let wait = !crate::toggled!("VICTORY_CLAMP_NO_WAIT", on);
        if wait {
            l.ResourceBarrier(&[uav_barrier()]);
        }
        if records > 0 {
            l.SetComputeRootSignature(&c.root);
            l.SetPipelineState(&c.pso);
            l.SetComputeRoot32BitConstants(0, 7, constants.as_ptr().cast(), 0);
            l.SetComputeRootShaderResourceView(1, src_gpu);
            l.SetComputeRootShaderResourceView(2, count_gpu);
            l.SetComputeRootUnorderedAccessView(3, dst_gpu);
            l.SetComputeRootUnorderedAccessView(4, budget);
            l.SetComputeRootUnorderedAccessView(5, notes);
            l.Dispatch(records.div_ceil(64), 1, 1);
        }
        // The budget's charges in order for the next clamp of the list.
        l.ResourceBarrier(&[uav_barrier()]);
    }
    let _ = bytes;
    crate::clamp_ring::readable(l, dst)
}

/// [`record_clamp_as`] into `list`'s scratch buffer `dst`, from the state
/// the list left it in; afterwards the list knows it is readable as
/// indirect arguments. `note`: as [`bound_dispatch`]'s.
#[allow(clippy::too_many_arguments)]
fn clamp_into(
    list: &HostList,
    c: &Clamp,
    dst: &ID3D12Resource,
    budget: u64,
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    spec: (u32, u32, u32),
    ahead: bool,
    note: Option<(u64, u32)>,
) -> bool {
    let before = list.indirect_state(dst);
    let recorded = record_clamp_as(
        c,
        &list.list,
        (dst, before),
        budget,
        src,
        count,
        spec,
        ahead,
        note,
    );
    if recorded {
        list.indirect_readable(dst);
    }
    recorded
}

/// Records the clamp into `dst`, which is in state `before` (common, or
/// indirect arguments after an earlier clamp into it), and leaves `dst` in
/// `INDIRECT_ARGUMENT`. `ahead`: the records are a window clamped ahead of
/// their draws ([`bound_ahead`]); `note`: as [`bound_dispatch`]'s. False,
/// with nothing recorded, if the layout or the addresses do not fit the
/// clamp.
#[allow(clippy::too_many_arguments)]
fn record_clamp_as(
    c: &Clamp,
    l: &ID3D12GraphicsCommandList,
    (dst, before): (&ID3D12Resource, D3D12_RESOURCE_STATES),
    budget: u64,
    (src, src_offset): (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    (kind, stride, records): (u32, u32, u32),
    ahead: bool,
    note: Option<(u64, u32)>,
) -> bool {
    // SAFETY: a live D3D12 buffer resource.
    let dst_gpu = unsafe { dst.GetGPUVirtualAddress() };
    let Some((constants, src_gpu, count_gpu)) = clamp_constants(
        dst_gpu,
        budget,
        (src, src_offset),
        count,
        (kind, stride, records),
        ahead,
        note,
    ) else {
        return false;
    };
    // Without notes the slot is ~0 and nothing is written there.
    let notes = note.map_or(budget, |n| n.0);
    // SAFETY: an open list; our root signature and pipeline; live source,
    // count, scratch destination, and budget buffers. `src` and `count` stay
    // in `COMMON` / `GENERIC_READ` via implicit buffer promotion while `dst`
    // transitions `before -> UNORDERED_ACCESS -> INDIRECT_ARGUMENT`. Moving
    // it out of `INDIRECT_ARGUMENT` orders this clamp's writes after every
    // earlier execution's reads of the scratch buffer; nothing else writes it.
    // Diagnostics: counted; `VICTORY_BARRIER_TEST=indirect` leaves the two
    // waits for every earlier shader write out (the state changes stay).
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::IndirectBounded, 1);
    // `VICTORY_CLAMP_NO_WAIT=1` (diagnostics, flippable by `VICTORY_AB`):
    // the same, for an in-run A/B of what the drain before each clamp costs
    // (m1 trace 496/502: 979 of ~19 us a frame). Not a way to run: the
    // clamp may read arguments the title is still writing.
    #[cfg(feature = "diagnostics")]
    let waits =
        crate::copystat::barrier_test() & 2 == 0 && !crate::toggled!("VICTORY_CLAMP_NO_WAIT");
    #[cfg(not(feature = "diagnostics"))]
    let waits = true;
    let first = [
        uav_barrier(),
        transition(dst, before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
    ];
    let second = [
        uav_barrier(),
        transition(
            dst,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ),
    ];
    let skip = usize::from(!waits);
    unsafe {
        // Earlier shader writes (the title's argument and count passes) first.
        l.ResourceBarrier(&first[skip..]);
        if records > 0 {
            l.SetComputeRootSignature(&c.root);
            l.SetPipelineState(&c.pso);
            l.SetComputeRoot32BitConstants(0, 7, constants.as_ptr().cast(), 0);
            l.SetComputeRootShaderResourceView(1, src_gpu);
            l.SetComputeRootShaderResourceView(2, count_gpu);
            l.SetComputeRootUnorderedAccessView(3, dst_gpu);
            l.SetComputeRootUnorderedAccessView(4, budget);
            l.SetComputeRootUnorderedAccessView(5, notes);
            l.Dispatch(records.div_ceil(64), 1, 1);
        }
        l.ResourceBarrier(&second[skip..]);
    }
    true
}

/// The clamp's root constants and the source and count addresses it reads
/// for records of `kind`, `stride` bytes apart, into `dst_gpu`; `None` if
/// the layout or an address does not fit the clamp.
#[allow(clippy::too_many_arguments)]
fn clamp_constants(
    dst_gpu: u64,
    budget: u64,
    (src, src_offset): (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    (kind, stride, records): (u32, u32, u32),
    ahead: bool,
    note: Option<(u64, u32)>,
) -> Option<([u32; 7], u64, u64)> {
    let Some(bytes) = validate_layout(
        (kind, stride, records),
        src_offset,
        count.map(|(_, off)| off),
    ) else {
        return None;
    };
    // SAFETY: a live D3D12 buffer resource.
    let src_base = unsafe { src.GetGPUVirtualAddress() };
    if !src_base.is_multiple_of(4) || !dst_gpu.is_multiple_of(4) || !budget.is_multiple_of(4) {
        return None;
    }
    let (src_gpu, args_offset) = match src_offset
        .checked_add(bytes)
        .filter(|&end| end <= u64::from(u32::MAX))
    {
        Some(_) => (src_base, src_offset as u32),
        None => {
            let Some(rebased) = src_base.checked_add(src_offset) else {
                return None;
            };
            (rebased, 0)
        }
    };
    let (count_gpu, has_count, count_offset) = match count {
        Some((buf, off)) => {
            // SAFETY: a live D3D12 buffer resource.
            let base = unsafe { buf.GetGPUVirtualAddress() };
            if !base.is_multiple_of(4) {
                return None;
            }
            match off.checked_add(4).filter(|&end| end <= u64::from(u32::MAX)) {
                Some(_) => (base, 1u32, off as u32),
                None => {
                    let Some(rebased) = base.checked_add(off) else {
                        return None;
                    };
                    (rebased, 1u32, 0u32)
                }
            }
        }
        None => (src_gpu, 0u32, 0u32),
    };
    let constants = [
        kind,
        stride,
        records,
        args_offset,
        has_count | (u32::from(ahead) << 1),
        count_offset,
        note.map_or(u32::MAX, |n| n.1),
    ];
    Some((constants, src_gpu, count_gpu))
}

/// Records the clamp of up to `records` records into `dst_gpu` (a slot of
/// a buffer the caller keeps writable), with no barrier: for clamps
/// gathered in a list of their own before the list that draws
/// (`crate::indirect_hoist`), each into its own slot. Replaces `l`'s compute
/// root signature and pipeline. False, with nothing recorded, if the layout
/// or the addresses do not fit the clamp.
pub(crate) fn record_clamp_into(
    l: &ID3D12GraphicsCommandList,
    dst_gpu: u64,
    budget: u64,
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    spec: (u32, u32, u32),
    note: Option<(u64, u32)>,
    bound: &mut bool,
) -> bool {
    let Some(c) = clamp() else {
        return false;
    };
    let Some((constants, src_gpu, count_gpu)) =
        clamp_constants(dst_gpu, budget, src, count, spec, false, note)
    else {
        return false;
    };
    if spec.2 == 0 {
        return true;
    }
    // SAFETY: an open list; our root signature and pipeline; live source,
    // count, destination and budget buffers (the notes slot is the budget's:
    // no note is written for draws).
    // `bound`: the clamps before this one in `l` bound the signature,
    // pipeline and budget already (`crate::once_per_list::clamp_bind`; only
    // clamps record compute state in a clamp prelude, all with the same
    // three).
    unsafe {
        if !*bound {
            l.SetComputeRootSignature(&c.root);
            l.SetPipelineState(&c.pso);
            l.SetComputeRootUnorderedAccessView(4, budget);
            *bound = crate::once_per_list::clamp_bind();
        }
        // The notes slot: the program's notes for a dispatch
        // (`indirect_split`), as the inline clamp binds them. Bound for
        // every clamp: a dispatch's note written through the budget (256
        // bytes) at its slot times 8 overwrote the budget's words, and past
        // its end wrote out of bounds (runs 525/529: the card hung in a
        // hoisted prelude with VICTORY_HOIST_DISPATCH=1).
        l.SetComputeRootUnorderedAccessView(5, note.map_or(budget, |n| n.0));
        l.SetComputeRoot32BitConstants(0, 7, constants.as_ptr().cast(), 0);
        l.SetComputeRootShaderResourceView(1, src_gpu);
        l.SetComputeRootShaderResourceView(2, count_gpu);
        l.SetComputeRootUnorderedAccessView(3, dst_gpu);
        l.Dispatch(spec.2.div_ceil(64), 1, 1);
    }
    true
}

/// The clamp built for batches (`BATCH`: a table row a group, one source
/// and count buffer a dispatch), made once.
fn batch_clamp() -> Option<&'static Clamp> {
    static CLAMP: std::sync::OnceLock<Option<Clamp>> = std::sync::OnceLock::new();
    CLAMP
        .get_or_init(|| {
            let device = &host()?.device;
            match make_from(
                device,
                &format!(
                    "#define BATCH 1
{SOURCE}"
                ),
            ) {
                Ok(c) => Some(c),
                Err(e) => {
                    tracing::warn!(error = %e, "no batched argument clamp: clamps one by one");
                    None
                }
            }
        })
        .as_ref()
}

/// Whether the batched clamp is available (made on first use).
pub(crate) fn batch_ready() -> bool {
    batch_clamp().is_some()
}

/// The bit of a batched row's `has_count` word that has the clamp store
/// the execution's count (`BATCH`: `has_count & 8u`). Bits 0 and 1 are the
/// clamp's own (a count buffer, a window); bit 2 is left clear (the fork's
/// `VICTORY_INDIRECT_GATHER` gives it another meaning).
const BATCH_COUNT_BIT: u32 = 3;

/// One execution's records in a batched clamp: its rows (a group of 64
/// records each, eight words as the `BATCH` shader reads them) and the
/// source and count addresses every row of its dispatch shares. `dst_offset`:
/// where its records go in the destination; `word`: the clamp stores the
/// execution's count after its records (one row at most: 64 records or
/// fewer), at [`count_word_at`]. `None` if the layout or an address does
/// not fit the clamp.
pub(crate) fn batch_rows(
    dst_offset: u32,
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    (kind, stride, records): (u32, u32, u32),
    word: bool,
) -> Option<(Vec<[u32; 8]>, u64, u64)> {
    if !dst_offset.is_multiple_of(16) || (word && records > 64) || (kind > 1 && kind != 10) {
        return None;
    }
    // The destination's own address is checked by the caller (a slot of
    // a buffer of ours); 0 here stands for an aligned one.
    let (c, src_gpu, count_gpu) =
        clamp_constants(0, 0, src, count, (kind, stride, records), false, None)?;
    let flags = c[4] | (u32::from(word) << BATCH_COUNT_BIT);
    let rows = (0..records.div_ceil(64))
        .map(|g| [c[0], c[1], c[2], c[3], flags, c[5], dst_offset, g * 64])
        .collect();
    Some((rows, src_gpu, count_gpu))
}

/// Where a batched clamp with `word` set stores the count of the
/// execution whose `records` records of `stride` bytes start at
/// `dst_offset` (as the `BATCH` shader computes it).
pub(crate) fn count_word_at(dst_offset: u32, stride: u32, records: u32) -> u64 {
    (u64::from(dst_offset) + u64::from(stride) * u64::from(records)).next_multiple_of(16)
}

/// A row of a batched clamp with what its dispatch shares: the source
/// and count addresses and the destination buffer's address (`BATCH`).
pub(crate) type BatchRow = ((u64, u64, u64), [u32; 8]);

/// Records the batched clamp of `rows`: sorted by what they share (each
/// execution's rows stay in order), written to the table at `table` (GPU
/// address, mapped memory of at least 32 bytes a row, kept until the list
/// has run), and one dispatch for each run of rows that share source,
/// count and destination, the pipeline bound once, charging `budget`, with
/// no barrier. The number of dispatches; `None`, with nothing recorded,
/// if there is no batched clamp.
pub(crate) fn record_batches(
    l: &ID3D12GraphicsCommandList,
    rows: &mut [BatchRow],
    table: (u64, *mut u8),
    budget: u64,
) -> Option<u32> {
    record_batches_with(batch_clamp()?, l, rows, table, budget)
}

fn record_batches_with(
    c: &Clamp,
    l: &ID3D12GraphicsCommandList,
    rows: &mut [BatchRow],
    (table_gpu, table): (u64, *mut u8),
    budget: u64,
) -> Option<u32> {
    if rows.is_empty() {
        return Some(0);
    }
    rows.sort_by_key(|(key, _)| *key);
    let words: Vec<u32> = rows.iter().flat_map(|(_, r)| r.iter().copied()).collect();
    // SAFETY: the caller's mapped memory holds 32 bytes a row; the rows
    // are plain words.
    unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), table.cast::<u32>(), words.len()) };
    let mut first = 0;
    let mut dispatches = 0;
    // SAFETY: an open list; our root signature and pipeline; live table,
    // source, count, destination and budget buffers (the notes slot is the
    // budget's: no note is written for draws).
    unsafe {
        l.SetComputeRootSignature(&c.root);
        l.SetPipelineState(&c.pso);
        l.SetComputeRootUnorderedAccessView(4, budget);
        l.SetComputeRootUnorderedAccessView(5, budget);
        l.SetComputeRootShaderResourceView(6, table_gpu);
        while first < rows.len() {
            let key = rows[first].0;
            // A group per row, at most 65,535 a dispatch.
            let run = rows[first..]
                .iter()
                .take(65_535)
                .take_while(|(k, _)| *k == key)
                .count();
            l.SetComputeRoot32BitConstant(0, first as u32, 0);
            l.SetComputeRootShaderResourceView(1, key.0);
            l.SetComputeRootShaderResourceView(2, key.1);
            l.SetComputeRootUnorderedAccessView(3, key.2);
            l.Dispatch(run as u32, 1, 1);
            first += run;
            dispatches += 1;
        }
    }
    Some(dispatches)
}

/// The most records of one argument buffer gathered for a list
/// ([`gather`]): a multiple of the clamp's 64 threads a group, so that the
/// threads past the last record read inside the table.
pub(crate) const GATHER_MOST: u32 = 4096;
/// The widest record gathered: its slot in the scratch buffer.
pub(crate) const GATHER_STRIDE: u32 = 32;

/// The records of one argument buffer that a list's draws read, to be
/// clamped in one pass before the list runs ([`gather`]): the buffer (a
/// host copy, and its number), the records' kind and stride, the scratch
/// buffer whose slot `i` holds record `i` clamped, and the table of the
/// records' offsets in the buffer (upload memory of the list).
pub(crate) struct GatherSet {
    pub(crate) src: ID3D12Resource,
    pub(crate) src_id: u64,
    pub(crate) kind: u32,
    pub(crate) stride: u32,
    pub(crate) scratch: ID3D12Resource,
    table_gpu: u64,
    table: usize,
    /// A record's offset in the buffer, and its slot.
    slots: std::collections::HashMap<u32, u32>,
}

// SAFETY: D3D12 objects are free-threaded; the table is the list's own
// upload memory, written under the list's lock before the list is submitted.
unsafe impl Send for GatherSet {}

impl GatherSet {
    pub(crate) fn new(
        src: ID3D12Resource,
        src_id: u64,
        (kind, stride): (u32, u32),
        scratch: ID3D12Resource,
        (table_gpu, table): (u64, *mut u8),
    ) -> Self {
        Self {
            src,
            src_id,
            kind,
            stride,
            scratch,
            table_gpu,
            table: table as usize,
            slots: Default::default(),
        }
    }

    /// The records gathered so far.
    pub(crate) fn records(&self) -> u32 {
        self.slots.len() as u32
    }

    /// The slot of the record at `offset`: the one it has, or the next
    /// free one. None when the set is full.
    pub(crate) fn slot(&mut self, offset: u32) -> Option<u32> {
        if let Some(&slot) = self.slots.get(&offset) {
            return Some(slot);
        }
        let slot = self.slots.len() as u32;
        if slot >= GATHER_MOST {
            return None;
        }
        // SAFETY: the table holds `GATHER_MOST` words.
        unsafe {
            (self.table as *mut u32)
                .add(slot as usize)
                .write_volatile(offset)
        };
        self.slots.insert(offset, slot);
        Some(slot)
    }

    /// The scratch buffer `src`'s set uses, to keep for the list's next recording.
    pub(crate) fn into_scratch(self) -> ID3D12Resource {
        self.scratch
    }
}

/// Whether [`gather`] can take a record of `kind` and `stride` at `offset`
/// of a buffer at `src_gpu`: what [`record_gather_as`] asks of its
/// arguments, checked when the record is taken, because a record once
/// given a slot is drawn from the slot.
pub(crate) fn gatherable(src_gpu: u64, offset: u64, (kind, stride): (u32, u32)) -> Option<u32> {
    let min = min_stride(kind)?;
    if stride < min
        || stride > GATHER_STRIDE
        || !stride.is_multiple_of(4)
        || !offset.is_multiple_of(4)
        || !src_gpu.is_multiple_of(4)
    {
        return None;
    }
    u32::try_from(offset)
        .ok()
        .filter(|o| o.checked_add(stride).is_some())
}

/// For a single record of `kind` and `stride` at `offset` of the host copy
/// `src` (its number `src_id`) that a draw of `list` is about to read: a
/// slot in the list's scratch buffer for that argument buffer, which the
/// list's prelude fills with the record clamped, in one pass with all the
/// other records the list's draws read (`HostList::prelude`,
/// [`record_gathers`]). Nothing is recorded in the list. The scratch
/// buffer and the record's place in it; None if the list no longer
/// gathers (something in it may write arguments), the set is full, or the
/// record does not fit the clamp: the caller clamps it as before.
///
/// Why: the title keeps its mesh records scattered through one argument
/// buffer of about 100 MB (from one draw to the next 16 to 33,056 bytes
/// on, or back), so a window of records at one step cannot serve them, and
/// about 1,450 draws a frame each had a compute pass of ours in front of
/// them: the card left drawing for compute and came back, about nine
/// microseconds each (run 243, and the windows' own measurement).
pub(crate) fn gather(
    list: &HostList,
    (src, src_id): (&ID3D12Resource, u64),
    offset: u64,
    spec: (u32, u32),
) -> Option<(ID3D12Resource, u64)> {
    clamp()?;
    // SAFETY: a live D3D12 buffer resource.
    let Some(offset) = gatherable(unsafe { src.GetGPUVirtualAddress() }, offset, spec) else {
        GATHER_NONE[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return None;
    };
    list.gather_slot(src, src_id, offset, spec)
}

/// Since the last line: records that got no slot because they do not fit
/// the clamp, because their list had stopped gathering, because the list
/// gathers from too many buffers, because their set was full, because a
/// buffer could not be made.
pub(crate) static GATHER_NONE: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Records the clamp of `records` gathered records into `dst`, which is in
/// state `before`, and leaves `dst` in `INDIRECT_ARGUMENT`: record `i` is
/// read at the offset word `i` of the table at `table_gpu` names, in the
/// buffer `src`, and stored clamped at `i * stride`. Charged to the budget
/// word at `budget` as records clamped one by one are. False, with nothing
/// recorded, if the layout or the addresses do not fit the clamp.
fn record_gather_as(
    c: &Clamp,
    l: &ID3D12GraphicsCommandList,
    (dst, before): (&ID3D12Resource, D3D12_RESOURCE_STATES),
    budget: u64,
    src: &ID3D12Resource,
    table_gpu: u64,
    (kind, stride, records): (u32, u32, u32),
) -> bool {
    // SAFETY: live D3D12 buffer resources.
    let (src_gpu, dst_gpu) = unsafe { (src.GetGPUVirtualAddress(), dst.GetGPUVirtualAddress()) };
    if gatherable(src_gpu, 0, (kind, stride)).is_none()
        || records == 0
        || records > GATHER_MOST
        || !dst_gpu.is_multiple_of(4)
        || !budget.is_multiple_of(4)
        || !table_gpu.is_multiple_of(4)
    {
        return false;
    }
    // The seventh constant: no notes (`note` ~0), as for every draw.
    let constants = [kind, stride, records, 0u32, 4u32, 0u32, u32::MAX];
    let first = [
        uav_barrier(),
        transition(dst, before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
    ];
    let second = [
        uav_barrier(),
        transition(
            dst,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ),
    ];
    // SAFETY: an open list; our root signature and pipeline; live source,
    // table, scratch destination and budget buffers. The first wait puts
    // the pass behind every earlier shader write (the title's argument
    // passes of the lists before); the second puts the list's draws behind
    // the pass.
    unsafe {
        l.ResourceBarrier(&first);
        l.SetComputeRootSignature(&c.root);
        l.SetPipelineState(&c.pso);
        l.SetComputeRoot32BitConstants(0, 7, constants.as_ptr().cast(), 0);
        l.SetComputeRootShaderResourceView(1, src_gpu);
        l.SetComputeRootShaderResourceView(2, table_gpu);
        l.SetComputeRootUnorderedAccessView(3, dst_gpu);
        l.SetComputeRootUnorderedAccessView(4, budget);
        // No notes are written (`note` ~0); the slot is bound all the same.
        l.SetComputeRootUnorderedAccessView(5, budget);
        l.Dispatch(records.div_ceil(64), 1, 1);
        l.ResourceBarrier(&second);
    }
    true
}

/// Records, into a list's prelude `l`, the passes that fill the scratch
/// buffers of `sets` ([`gather`]), charged to the words of `budget`, which
/// is zeroed first (the gathered records have a budget of their own: the
/// list's own clamps zero and charge theirs inside the list, after this).
/// False if anything could not be recorded: the slots then hold no clamped
/// records and the list must not run.
pub(crate) fn record_gathers(
    l: &ID3D12GraphicsCommandList,
    sets: &[GatherSet],
    budget: &ID3D12Resource,
) -> bool {
    use windows::core::Interface;
    let (Some(c), Ok(l2)) = (clamp(), l.cast::<ID3D12GraphicsCommandList2>()) else {
        return false;
    };
    // SAFETY: a live buffer.
    let at = unsafe { budget.GetGPUVirtualAddress() };
    // The budget and every diagnostic word after it (mesh 4, 8; dispatch
    // 12, 16).
    let zeros = [0u64, 4, 8, 12, 16].map(|offset| D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
        Dest: at + offset,
        Value: 0,
    });
    // SAFETY: an open list; the budget buffer is the list's own and common
    // between its runs.
    unsafe {
        l.ResourceBarrier(&[transition(
            budget,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )]);
        l2.WriteBufferImmediate(zeros.len() as u32, zeros.as_ptr(), None);
        l.ResourceBarrier(&[transition(
            budget,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )]);
    }
    let mut all = true;
    for set in sets.iter().filter(|s| s.records() > 0) {
        all &= record_gather_as(
            c,
            l,
            (&set.scratch, D3D12_RESOURCE_STATE_COMMON),
            at,
            &set.src,
            set.table_gpu,
            (set.kind, set.stride, set.records()),
        );
    }
    // SAFETY: as above.
    unsafe {
        l.ResourceBarrier(&[transition(
            budget,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        )]);
    }
    all
}

/// Whether every draw served from a window is checked against a fresh
/// clamp of its record (`VICTORY_INDIRECT_WINDOW_CHECK=1`, with
/// `VICTORY_INDIRECT_WINDOW=1`; off by default). A window clamps its
/// records once, ahead of their draws; if anything wrote a record between
/// the window's clamp and its draw, the draw reads the old one. The check
/// clamps the record again just before the draw (into a buffer of its own,
/// charging a budget of its own) and compares the two on the card: the
/// counts are logged ("window check"), and the first record that differs in
/// each run of a list is named. For telling whether windows can be trusted
/// in a scene before they are on by default; it costs a clamp and a compare
/// per window draw.
pub(crate) fn window_check() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_INDIRECT_WINDOW_CHECK").is_some_and(|v| v == "1"))
}

/// The compare of [`window_check`]: `words` dwords of the record a window
/// clamped (`t0`) against the same record clamped just now (`t1`). Counts
/// the checks and the records that differ in `u0`, keeps the first record
/// that differs there (eight dwords of each), and zeroes the fresh clamp's
/// own budget (`u1`) for the next check.
const CHECK_SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=1, b0), SRV(t0), SRV(t1), UAV(u0), UAV(u1)"
cbuffer Check : register(b0) {
    uint words;
};
ByteAddressBuffer window_record : register(t0);
ByteAddressBuffer fresh_record : register(t1);
RWByteAddressBuffer results : register(u0);
RWByteAddressBuffer fresh_budget : register(u1);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    bool same = true;
    for (uint i = 0; i < words; i++) {
        if (window_record.Load(4 * i) != fresh_record.Load(4 * i)) {
            same = false;
        }
    }
    uint was;
    results.InterlockedAdd(4, 1, was);
    if (!same) {
        uint before;
        results.InterlockedAdd(0, 1, before);
        if (before == 0) {
            for (uint k = 0; k < min(words, 8u); k++) {
                results.Store(8 + 4 * k, window_record.Load(4 * k));
                results.Store(40 + 4 * k, fresh_record.Load(4 * k));
            }
        }
    }
    fresh_budget.Store3(0, uint3(0, 0, 0));
}
"#;

fn compare() -> Option<&'static Clamp> {
    static COMPARE: std::sync::OnceLock<Option<Clamp>> = std::sync::OnceLock::new();
    COMPARE
        .get_or_init(|| {
            let device = &host()?.device;
            match make_from(device, CHECK_SOURCE) {
                Ok(c) => Some(c),
                Err(e) => {
                    tracing::warn!(error = %e, "no window check");
                    None
                }
            }
        })
        .as_ref()
}

/// A list's buffers for [`window_check`]: the fresh clamps' records and
/// budget (the card's memory), and the results (memory the CPU maps:
/// records that differed, checks, then the first differing record as the
/// window had it and as the fresh clamp made it, eight dwords each).
pub(crate) struct WindowCheck {
    args: ID3D12Resource,
    budget: ID3D12Resource,
    results: ID3D12Resource,
    data: usize,
}

// SAFETY: D3D12 objects are free-threaded; the mapping is read only at
// submission, when the list's last run has finished.
unsafe impl Send for WindowCheck {}
// SAFETY: as above.
unsafe impl Sync for WindowCheck {}

impl WindowCheck {
    pub(crate) fn new() -> Option<WindowCheck> {
        let host = host()?;
        let (results, data) = host.shared_buffer(256)?;
        // SAFETY: the mapping holds 256 bytes; nothing runs yet.
        unsafe { std::ptr::write_bytes(data, 0, 256) };
        Some(WindowCheck {
            args: host.uav_buffer(64 << 10)?,
            budget: host.uav_buffer(256)?,
            results,
            data: data as usize,
        })
    }

    /// What the list's last run found, zeroed for the next: checks, records
    /// that differed, and the first that did (as the window had it, as the
    /// fresh clamp made it). Only between runs of the list.
    pub(crate) fn take(&self) -> (u32, u32, [u32; 8], [u32; 8]) {
        let words = self.data as *mut u32;
        // SAFETY: the list's own mapped words; its last run has finished.
        unsafe {
            let at = |k: usize| words.add(k).read_volatile();
            let window = std::array::from_fn(|k| at(2 + k));
            let fresh = std::array::from_fn(|k| at(10 + k));
            let found = (at(1), at(0), window, fresh);
            std::ptr::write_bytes(words, 0, 18);
            found
        }
    }
}

/// Checks and differing records seen by [`window_check`] so far.
static CHECKED: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// [`window_check`] for a draw served from a window: the record of `kind`
/// at `src`, `step` bytes long, which the window clamped into `scratch` at
/// `at`, is clamped again into the list's check buffer and compared. Runs
/// compute work of ours, so the caller binds its pipeline again after it.
/// False if nothing was recorded.
pub(crate) fn check_hit(
    list: &HostList,
    src: (&ID3D12Resource, u64),
    (kind, step): (u32, u32),
    scratch: &ID3D12Resource,
    at: u64,
) -> bool {
    const CHECK_USE: usize = usize::MAX - 0x78;
    let (Some(c), Some(cmp), Some(check)) = (clamp(), compare(), list.window_check()) else {
        return false;
    };
    if list.first_use(CHECK_USE) {
        // At this recording's submission: what the list's last run found.
        let data = check.data;
        let words = WindowCheck {
            args: check.args.clone(),
            budget: check.budget.clone(),
            results: check.results.clone(),
            data,
        };
        list.defer_host(move || {
            let (checked, differed, window, fresh) = words.take();
            if checked == 0 {
                return;
            }
            use std::sync::atomic::Ordering::Relaxed;
            let total = CHECKED[0].fetch_add(u64::from(checked), Relaxed) + u64::from(checked);
            let bad = CHECKED[1].fetch_add(u64::from(differed), Relaxed) + u64::from(differed);
            if differed > 0 {
                tracing::warn!(
                    differed,
                    checked,
                    ?window,
                    ?fresh,
                    "window check: a draw served from a window read a record that \
                     differs from a fresh clamp of it"
                );
            }
            if total / 10_000 != (total - u64::from(checked)) / 10_000 {
                tracing::info!(checked = total, differed = bad, "window check");
            }
        });
    }
    // SAFETY: live buffers.
    let (budget, results, fresh, window) = unsafe {
        (
            check.budget.GetGPUVirtualAddress(),
            check.results.GetGPUVirtualAddress(),
            check.args.GetGPUVirtualAddress(),
            scratch.GetGPUVirtualAddress() + at,
        )
    };
    // The record again, by the window's rules, into the check's buffer
    // (common before and after every check).
    let common = D3D12_RESOURCE_STATE_COMMON;
    let spec = (kind, step, 1);
    if !record_clamp_as(
        c,
        &list.list,
        (&check.args, common),
        budget,
        src,
        None,
        spec,
        true,
        None,
    ) {
        return false;
    }
    let args = D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT;
    let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    let words = step / 4;
    // SAFETY: an open list; the compare's own root signature and pipeline;
    // the scratch buffer is readable as arguments (and stays so), the
    // check's buffer was left so by the clamp above.
    unsafe {
        list.list.ResourceBarrier(&[
            transition(scratch, args, D3D12_RESOURCE_STATES(args.0 | read.0)),
            transition(&check.args, args, read),
        ]);
        list.list.SetComputeRootSignature(&cmp.root);
        list.list.SetPipelineState(&cmp.pso);
        list.list
            .SetComputeRoot32BitConstants(0, 1, (&raw const words).cast(), 0);
        list.list.SetComputeRootShaderResourceView(1, window);
        list.list.SetComputeRootShaderResourceView(2, fresh);
        list.list.SetComputeRootUnorderedAccessView(3, results);
        list.list.SetComputeRootUnorderedAccessView(4, budget);
        list.list.Dispatch(1, 1, 1);
        list.list.ResourceBarrier(&[
            transition(scratch, D3D12_RESOURCE_STATES(args.0 | read.0), args),
            transition(&check.args, read, common),
        ]);
    }
    true
}

fn uav_barrier() -> D3D12_RESOURCE_BARRIER {
    crate::indirect_hoist::barrier_made(1);
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: std::mem::ManuallyDrop::new(None),
            }),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Foundation::HANDLE;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    use windows::Win32::Graphics::Dxgi::*;
    use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
    use windows::core::Interface;

    const WORKER_CS: &str = r#"
#define RS "UAV(u0)"
RWByteAddressBuffer hits : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    uint prev;
    hits.InterlockedAdd(0, 1, prev);
}
"#;

    struct WarpHarness {
        device: ID3D12Device,
        queue: ID3D12CommandQueue,
        allocator: ID3D12CommandAllocator,
        list: ID3D12GraphicsCommandList,
        fence: ID3D12Fence,
        submitted: u64,
        event: HANDLE,
        clamp: Clamp,
        worker: Clamp,
    }

    impl WarpHarness {
        fn new() -> Option<Self> {
            crate::gate::warp("indirect::WarpHarness");
            // SAFETY: plain DXGI WARP query and D3D12 test harness setup.
            unsafe {
                let factory: IDXGIFactory4 =
                    CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
                let adapter: IDXGIAdapter = factory.EnumWarpAdapter().ok()?;
                let desc = adapter.cast::<IDXGIAdapter1>().ok()?.GetDesc1().ok()?;
                if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0 {
                    return None;
                }
                let mut device: Option<ID3D12Device> = None;
                D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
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
                let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
                let event = CreateEventW(None, false, false, None).ok()?;
                let clamp = make_for(&device).expect("clamp shader must compile on WARP");
                let worker = compile_cs(&device, WORKER_CS).expect("worker shader must compile");
                Some(Self {
                    device,
                    queue,
                    allocator,
                    list,
                    fence,
                    submitted: 0,
                    event,
                    clamp,
                    worker,
                })
            }
        }

        /// CPU-mapped L0 write-back buffer matching `Shadow`'s heap type.
        fn shared_buffer(&self, size: u64) -> (ID3D12Resource, *mut u8, u64) {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: size.max(4),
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
            };
            let mut buffer: Option<ID3D12Resource> = None;
            let mut data = std::ptr::null_mut();
            // SAFETY: plain buffer creation and persistent CPU mapping.
            unsafe {
                self.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut buffer,
                    )
                    .unwrap();
                let buffer = buffer.unwrap();
                buffer.Map(0, None, Some(&mut data)).unwrap();
                let gpu = buffer.GetGPUVirtualAddress();
                (buffer, data.cast(), gpu)
            }
        }

        /// Device-local `DEFAULT`-heap UAV scratch buffer.
        fn default_uav(&self, size: u64) -> ID3D12Resource {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: size.max(64 << 10),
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
            };
            let mut buffer: Option<ID3D12Resource> = None;
            // SAFETY: plain device-local buffer creation.
            unsafe {
                self.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut buffer,
                    )
                    .unwrap();
            }
            buffer.unwrap()
        }

        fn signature(&self, kind: u32, stride: u32) -> ID3D12CommandSignature {
            let arg = D3D12_INDIRECT_ARGUMENT_DESC {
                Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32),
                ..Default::default()
            };
            let desc = D3D12_COMMAND_SIGNATURE_DESC {
                ByteStride: stride,
                NumArgumentDescs: 1,
                pArgumentDescs: &arg,
                NodeMask: 0,
            };
            let mut sig: Option<ID3D12CommandSignature> = None;
            // SAFETY: valid single-argument command signature description.
            unsafe {
                self.device
                    .CreateCommandSignature(&desc, None::<&ID3D12RootSignature>, &mut sig)
                    .unwrap();
            }
            sig.unwrap()
        }

        fn submit_and_wait(&mut self) {
            self.submitted += 1;
            // SAFETY: closing, executing, waiting on fence, and resetting our list.
            unsafe {
                self.list.Close().unwrap();
                let cmd: ID3D12CommandList = self.list.cast().unwrap();
                self.queue.ExecuteCommandLists(&[Some(cmd)]);
                self.queue.Signal(&self.fence, self.submitted).unwrap();
                self.fence
                    .SetEventOnCompletion(self.submitted, self.event)
                    .unwrap();
                WaitForSingleObject(self.event, INFINITE);
                self.allocator.Reset().unwrap();
                self.list.Reset(&self.allocator, None).unwrap();
            }
        }
    }

    fn compile_cs(device: &ID3D12Device, source: &str) -> windows::core::Result<Clamp> {
        let mut code: Option<ID3DBlob> = None;
        // SAFETY: source and entry names outlive `D3DCompile`.
        unsafe {
            D3DCompile(
                source.as_ptr().cast(),
                source.len(),
                s!("worker"),
                None,
                None,
                s!("main"),
                s!("cs_5_1"),
                0,
                0,
                &mut code,
                None,
            )?;
            let code = code.unwrap();
            let bytes = std::slice::from_raw_parts(
                code.GetBufferPointer().cast::<u8>(),
                code.GetBufferSize(),
            );
            let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes)?;
            let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: bytes.as_ptr().cast(),
                    BytecodeLength: bytes.len(),
                },
                ..Default::default()
            })?;
            Ok(Clamp { root, pso })
        }
    }

    /// The compare of copies in the card's memory (`crate::host`), on the
    /// software adapter. Told 1 it flags the pieces whose bytes are not
    /// what was hashed last and leaves the hashes: a piece a shader changed
    /// and a later one changed back then looks untouched, which is right
    /// only if the piece was fetched after both. Told 2 (submissions sent
    /// ahead with the relay, whose pieces are fetched flight by flight) it
    /// stores the hash it made: each compare flags what changed since the
    /// compare before it, also a change back.
    #[test]
    fn warp_card_compare_stores_the_hash_it_made_when_told() {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        let compare = compile_cs(&warp.device, crate::host::CARD_COMPARE)
            .expect("the card compare must compile on WARP");
        const PIECE: usize = 64 << 10;
        const PIECES: u32 = 3;
        let size = PIECE * PIECES as usize;
        let (_now, now_ptr, now_gpu) = warp.shared_buffer(size as u64);
        let (_hashes, _, hashes_gpu) = warp.shared_buffer(16 * u64::from(PIECES));
        let (_differs, differs_ptr, differs_gpu) = warp.shared_buffer(64);
        let content: Vec<u8> = (0..size).map(|i| (i * 31 + i / 251) as u8).collect();
        // SAFETY: the mapping holds `size` bytes.
        unsafe { std::ptr::copy_nonoverlapping(content.as_ptr(), now_ptr, size) };
        // One pass over the three pieces; what it left in `differs` (7s
        // where it stored nothing).
        let run = |warp: &mut WarpHarness, mode: u32| -> [u32; 3] {
            // SAFETY: our open list, live buffers, the compare's own root
            // signature; the mappings hold what is read and written.
            unsafe {
                for piece in 0..PIECES as usize {
                    differs_ptr.cast::<u32>().add(piece).write_volatile(7);
                }
                warp.list.SetComputeRootSignature(&compare.root);
                warp.list.SetPipelineState(&compare.pso);
                let constants = [0u32, 0, size as u32, PIECES, 0, mode];
                warp.list
                    .SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
                warp.list.SetComputeRootShaderResourceView(1, now_gpu);
                warp.list.SetComputeRootUnorderedAccessView(2, hashes_gpu);
                warp.list.SetComputeRootUnorderedAccessView(3, differs_gpu);
                let (x, y, z) = crate::host::card_compare_groups(PIECES);
                warp.list.Dispatch(x, y, z);
            }
            warp.submit_and_wait();
            // SAFETY: as above.
            [0, 1, 2].map(|piece| unsafe { differs_ptr.cast::<u32>().add(piece).read_volatile() })
        };
        let at = PIECE + 1234;
        // SAFETY (each): inside the mapping.
        let set = |value: u8| unsafe { now_ptr.add(at).write_volatile(value) };
        // 0: the hashes are stored, nothing is flagged.
        assert_eq!(run(&mut warp, 0), [7, 7, 7]);
        assert_eq!(run(&mut warp, 1), [0, 0, 0]);
        // A change in the second piece: flagged, and with 1 flagged again
        // (the hash stays the old one).
        set(content[at] ^ 0x40);
        assert_eq!(run(&mut warp, 1), [0, 1, 0]);
        assert_eq!(run(&mut warp, 1), [0, 1, 0]);
        // Changed back: with 1 the piece looks untouched.
        set(content[at]);
        assert_eq!(run(&mut warp, 1), [0, 0, 0]);
        // With 2 the change is flagged once, and the hash is the new one.
        set(content[at] ^ 0x40);
        assert_eq!(run(&mut warp, 2), [0, 1, 0]);
        assert_eq!(run(&mut warp, 2), [0, 0, 0]);
        // Changed back: flagged, where 1 saw nothing.
        set(content[at]);
        assert_eq!(run(&mut warp, 2), [0, 1, 0]);
        assert_eq!(run(&mut warp, 2), [0, 0, 0]);
    }

    const SPLIT_WORKER_CS: &str = r#"
#define RS "RootConstants(num32BitConstants=1, b0), UAV(u0)"
cbuffer Part : register(b0) { uint first; };
// A bit per group id x, then the groups that ran.
RWByteAddressBuffer marks : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main(uint3 group : SV_GroupID) {
    uint id = first + group.x;
    uint prev;
    marks.InterlockedOr((id / 32u) * 4u, 1u << (id % 32u), prev);
    marks.InterlockedAdd(65536u, 1u, prev);
}
"#;

    /// Clamps `records` split dispatch records (12 bytes each, `count` of
    /// them active when given) with notes at slot 2, and returns the
    /// scratch words and the notes.
    fn split_records(
        warp: &mut WarpHarness,
        records: &[[u32; 3]],
        count: Option<u32>,
    ) -> (Vec<u32>, [u32; 2]) {
        let n = records.len() as u32;
        let src: Vec<u8> = records
            .iter()
            .flatten()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let (src_buf, src_ptr, _) = warp.shared_buffer(src.len() as u64);
        let (count_buf, count_ptr, _) = warp.shared_buffer(4);
        let (_budget, budget_ptr, budget_gpu) = warp.shared_buffer(256);
        let (_notes, notes_ptr, notes_gpu) = warp.shared_buffer(64);
        let bytes = scratch_bytes(3, 12, n);
        let (readback, readback_ptr, _) = warp.shared_buffer(bytes);
        let dst = warp.default_uav(bytes);
        // SAFETY: mapped buffers of these sizes.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), src_ptr, src.len());
            (count_ptr as *mut u32).write_volatile(count.unwrap_or(0));
            std::ptr::write_bytes(budget_ptr, 0, 256);
            std::ptr::write_bytes(notes_ptr, 0, 64);
            std::ptr::write_bytes(readback_ptr, 0xEE, bytes as usize);
        }
        assert!(record_clamp_as(
            &warp.clamp,
            &warp.list,
            (&dst, D3D12_RESOURCE_STATE_COMMON),
            budget_gpu,
            (&src_buf, 0),
            count.map(|_| (&count_buf, 0)),
            (3, 12, n),
            false,
            Some((notes_gpu, 2)),
        ));
        // SAFETY: an open list; the scratch buffer, which the clamp left
        // readable as arguments, is copied for the check.
        unsafe {
            warp.list.ResourceBarrier(&[transition(
                &dst,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            warp.list.CopyBufferRegion(&readback, 0, &dst, 0, bytes);
        }
        warp.submit_and_wait();
        // SAFETY: the work is done; mapped buffers.
        unsafe {
            let words = std::slice::from_raw_parts(
                readback_ptr.cast::<u32>().cast_const(),
                bytes as usize / 4,
            )
            .to_vec();
            let notes = notes_ptr.cast::<u32>().add(4);
            (words, [notes.read_volatile(), notes.add(1).read_volatile()])
        }
    }

    /// A dispatch record becomes four parts of (first group, x, y, z): for
    /// 0, 65,535, 65,536 and 200,000 groups in x as `parts` says, y and z
    /// kept; the notes keep the widest x and count the records over 65,535;
    /// records past the count come out empty.
    #[test]
    fn warp_split_records_expand_into_parts() {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        let asked = [[0, 1, 1], [65_535, 2, 1], [65_536, 1, 3], [200_000, 1, 1]];
        let (words, notes) = split_records(&mut warp, &asked, None);
        for (i, [x, y, z]) in asked.into_iter().enumerate() {
            for (k, (first, part)) in crate::indirect_split::parts(x).into_iter().enumerate() {
                let at = (i * 4 + k) * 4;
                assert_eq!(
                    words[at..at + 4],
                    [first, part, y, z],
                    "record {i} ({x} groups), part {k}"
                );
            }
        }
        assert_eq!(
            notes,
            [200_000, 2],
            "the widest x, and the records over 65,535"
        );
        // A count of 2: records 2 and 3 run empty.
        let (words, _) = split_records(&mut warp, &asked, Some(2));
        for part in 8..16 {
            assert_eq!(words[part * 4 + 1], 0, "part {part} past the count");
        }
        assert_eq!(words[16..20], [0, 65_535, 2, 1], "record 1 still runs");
    }

    /// 200,000 groups in x run under the split command signature: every
    /// group id once, none past them.
    #[test]
    fn warp_split_dispatch_runs_every_group_once() {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        const X: u32 = 200_000;
        let worker = compile_cs(&warp.device, SPLIT_WORKER_CS).expect("split worker compiles");
        let signature = crate::indirect_split::make_signature(&warp.device, &worker.root, (0, 0))
            .expect("split command signature");
        let (src_buf, src_ptr, _) = warp.shared_buffer(12);
        let (_budget, budget_ptr, budget_gpu) = warp.shared_buffer(256);
        let (_marks, marks_ptr, marks_gpu) = warp.shared_buffer(65536 + 4);
        let bytes = scratch_bytes(3, 12, 1);
        let dst = warp.default_uav(bytes);
        // SAFETY: mapped buffers of these sizes.
        unsafe {
            let words = [X, 1, 1];
            std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), src_ptr, 12);
            std::ptr::write_bytes(budget_ptr, 0, 256);
            std::ptr::write_bytes(marks_ptr, 0, 65536 + 4);
        }
        assert!(record_clamp_as(
            &warp.clamp,
            &warp.list,
            (&dst, D3D12_RESOURCE_STATE_COMMON),
            budget_gpu,
            (&src_buf, 0),
            None,
            (3, 12, 1),
            false,
            None,
        ));
        // SAFETY: an open list; the worker's root signature and pipeline.
        unsafe {
            warp.list.SetComputeRootSignature(&worker.root);
            warp.list.SetPipelineState(&worker.pso);
            warp.list.SetComputeRoot32BitConstant(0, 0, 0);
            warp.list.SetComputeRootUnorderedAccessView(1, marks_gpu);
            warp.list
                .ExecuteIndirect(&signature, crate::indirect_split::PARTS, &dst, 0, None, 0);
        }
        warp.submit_and_wait();
        // SAFETY: the work is done; the mapping holds the marks.
        let (marks, ran) = unsafe {
            let words = marks_ptr.cast::<u32>().cast_const();
            (
                std::slice::from_raw_parts(words, 16384).to_vec(),
                words.add(16384).read_volatile(),
            )
        };
        assert_eq!(ran, X, "groups that ran");
        let set: u32 = marks.iter().map(|w| w.count_ones()).sum();
        assert_eq!(set, X, "distinct group ids");
        let full = (X / 32) as usize;
        assert!(
            marks[..full].iter().all(|&w| w == u32::MAX),
            "every id below"
        );
        assert_eq!(marks[full], (1u32 << (X % 32)) - 1, "none past the last");
    }

    /// The fetch inside flights (`crate::host::CARD_FETCH`), on the software
    /// adapter, in one list behind the compare as `Host::card_before`
    /// records it: each flagged piece takes a ticket and, while it is
    /// within the slots of the lowest ticket in the air, its bytes go to
    /// its slot; an unflagged piece's entry says so; a ticket past the
    /// slots is written but copies nothing.
    #[test]
    fn warp_card_fetch_copies_flagged_pieces_to_their_slots() {
        use crate::host::{CARD_COMPARE, CARD_FETCH, INFLIGHT_NONE, INFLIGHT_SLOT};
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        let compare =
            compile_cs(&warp.device, CARD_COMPARE).expect("the card compare must compile on WARP");
        let fetch =
            compile_cs(&warp.device, CARD_FETCH).expect("the card fetch must compile on WARP");
        const PIECE: usize = 64 << 10;
        const PIECES: u32 = 3;
        // The copy starts 40 bytes into its piece 0: piece 0 is short, the
        // others straddle title pieces and start off a multiple of 16.
        const SKEW: u32 = 40;
        let size = PIECE * PIECES as usize;
        let (_now, now_ptr, now_gpu) = warp.shared_buffer(size as u64);
        let (_hashes, _, hashes_gpu) = warp.shared_buffer(16 * u64::from(PIECES + 1));
        let (_differs, _, differs_gpu) = warp.shared_buffer(64);
        let (_table, table_ptr, table_gpu) = warp.shared_buffer(4 + 64);
        let slots = 1u32;
        let (_fetched, fetched_ptr, fetched_gpu) =
            warp.shared_buffer(INFLIGHT_SLOT * u64::from(slots));
        let content: Vec<u8> = (0..size).map(|i| (i * 31 + i / 251) as u8).collect();
        // SAFETY: the mappings hold what is written.
        unsafe {
            std::ptr::copy_nonoverlapping(content.as_ptr(), now_ptr, size);
            table_ptr.cast::<u32>().write_volatile(0);
        }
        let pieces = PIECES + 1;
        let run = |warp: &mut WarpHarness, mode: u32, landed: u32| -> Vec<u32> {
            // SAFETY: our open list, live buffers, the shaders' own root
            // signatures; the mappings hold what is read and written.
            unsafe {
                warp.list.SetComputeRootSignature(&compare.root);
                warp.list.SetPipelineState(&compare.pso);
                let constants = [0u32, SKEW, size as u32, pieces, 0, mode];
                warp.list
                    .SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
                warp.list.SetComputeRootShaderResourceView(1, now_gpu);
                warp.list.SetComputeRootUnorderedAccessView(2, hashes_gpu);
                warp.list.SetComputeRootUnorderedAccessView(3, differs_gpu);
                let (x, y, z) = crate::host::card_compare_groups(pieces);
                warp.list.Dispatch(x, y, z);
                if mode == 2 {
                    warp.list.ResourceBarrier(&[uav_barrier()]);
                    warp.list.SetComputeRootSignature(&fetch.root);
                    warp.list.SetPipelineState(&fetch.pso);
                    // Two groups for four pieces: the loop over pieces.
                    let constants = [0u32, SKEW, size as u32, pieces, 0, landed, slots, 2];
                    warp.list
                        .SetComputeRoot32BitConstants(0, 8, constants.as_ptr().cast(), 0);
                    warp.list.SetComputeRootShaderResourceView(1, now_gpu);
                    warp.list.SetComputeRootUnorderedAccessView(2, differs_gpu);
                    warp.list.SetComputeRootUnorderedAccessView(3, table_gpu);
                    warp.list.SetComputeRootUnorderedAccessView(4, fetched_gpu);
                    warp.list.Dispatch(2, 1, 1);
                }
            }
            warp.submit_and_wait();
            // SAFETY: as above.
            (0..=pieces as usize)
                .map(|i| unsafe { table_ptr.cast::<u32>().add(i).read_volatile() })
                .collect()
        };
        // SAFETY (each): inside the mapping of the copy.
        let set = |at: usize, value: u8| unsafe { now_ptr.add(at).write_volatile(value) };
        // SAFETY (each): the slot's mapping holds `INFLIGHT_SLOT` bytes.
        let slot = |len: usize| unsafe { std::slice::from_raw_parts(fetched_ptr, len).to_vec() };
        run(&mut warp, 0, 0);
        // Piece 2 of the copy (title piece 2: bytes 2 * 64 KiB - 40 on), its
        // slot from the multiple of 16 below to the one above its end.
        let from = 2 * PIECE - SKEW as usize;
        let widened = from & !15;
        assert_ne!(widened, from);
        set(from + 100, content[from + 100] ^ 0x40);
        let table = run(&mut warp, 2, 0);
        assert_eq!(table, [1, INFLIGHT_NONE, INFLIGHT_NONE, 0, INFLIGHT_NONE]);
        let mut wanted = content[widened..widened + INFLIGHT_SLOT as usize].to_vec();
        wanted[from + 100 - widened] ^= 0x40;
        assert_eq!(slot(INFLIGHT_SLOT as usize), wanted, "piece 2 in slot 0");
        // Two pieces flagged with one slot, ticket 0 not landed: tickets 1
        // and 2 get none and the slot keeps what it held.
        set(5, content[5] ^ 1);
        set(PIECE + 7, content[PIECE + 7] ^ 1);
        let table = run(&mut warp, 2, 0);
        assert_eq!(table[0], 3);
        let mut tickets = [table[1], table[2]];
        tickets.sort_unstable();
        assert_eq!(tickets, [1, 2]);
        assert_eq!(&table[3..], [INFLIGHT_NONE, INFLIGHT_NONE]);
        assert_eq!(slot(INFLIGHT_SLOT as usize), wanted);
        // Every ticket up to 2 landed: the next one, 3, gets slot 0. Piece
        // 0 starts at the copy's start.
        set(9, content[9] ^ 2);
        let table = run(&mut warp, 2, 3);
        assert_eq!(table, [4, 3, INFLIGHT_NONE, INFLIGHT_NONE, INFLIGHT_NONE]);
        let mut piece0 = content[..PIECE - SKEW as usize].to_vec();
        piece0[5] ^= 1;
        piece0[9] ^= 2;
        assert_eq!(slot(PIECE - SKEW as usize), piece0);
    }

    /// The clamp compiles with the system's compiler and the host takes it.
    #[test]
    fn gpu_argument_clamp_builds() {
        if super::host().is_none() {
            return; // no host GPU here
        }
        assert!(super::clamp().is_some());
    }

    #[test]
    fn rejects_unaligned_or_undersized_layouts() {
        assert_eq!(validate_layout((0, 16, 4), 0, None), Some(64));
        assert_eq!(validate_layout((1, 20, 4), 64, Some(128)), Some(80));
        assert_eq!(validate_layout((2, 12, 0), 0, Some(0)), Some(0));
        assert_eq!(validate_layout((10, 16, 2), 8, None), Some(32));
        // Undersized strides for each kind.
        assert_eq!(validate_layout((0, 12, 1), 0, None), None);
        assert_eq!(validate_layout((1, 16, 1), 0, None), None);
        assert_eq!(validate_layout((2, 8, 1), 0, None), None);
        assert_eq!(validate_layout((10, 8, 1), 0, None), None);
        // A split dispatch reads dispatch records.
        assert_eq!(validate_layout((3, 16, 1), 0, None), Some(16));
        assert_eq!(scratch_bytes(3, 16, 2), 128);
        // Unknown kind.
        assert_eq!(validate_layout((4, 16, 1), 0, None), None);
        // Unaligned stride, source offset, or count offset.
        assert_eq!(validate_layout((0, 18, 1), 0, None), None);
        assert_eq!(validate_layout((0, 16, 1), 2, None), None);
        assert_eq!(validate_layout((0, 16, 1), 0, Some(6)), None);
        // Total byte size exceeding 32-bit ByteAddressBuffer indexing.
        assert_eq!(validate_layout((1, 20, u32::MAX), 0, None), None);
    }

    /// Batched clamps (`crate::indirect_hoist`, `VICTORY_HOIST_BATCH`):
    /// executions from two source buffers and a count buffer, recorded
    /// interleaved, each clamped into its own place in one destination by
    /// one dispatch per source and count buffer. Each execution of 64
    /// records or fewer has its count stored after its records: up to its
    /// last record that runs anything (0 for an empty one), within the
    /// title's count; one of 100 records (two rows) has none and is
    /// clamped whole.
    #[test]
    fn warp_batches_clamp_each_execution_and_store_its_count() {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        let batch = make_from(&warp.device, &format!("#define BATCH 1\n{SOURCE}"))
            .expect("batched clamp must compile on WARP");
        const FILL: u32 = 0xA5A5_A5A5;
        let (a, a_ptr, _) = warp.shared_buffer(4096);
        let (b, b_ptr, _) = warp.shared_buffer(4096);
        let (c, c_ptr, _) = warp.shared_buffer(256);
        let (_budget, budget_ptr, budget_gpu) = warp.shared_buffer(256);
        let (_table, table_ptr, table_gpu) = warp.shared_buffer(4096);
        let (filler, filler_ptr, _) = warp.shared_buffer(4096);
        let (readback, readback_ptr, _) = warp.shared_buffer(4096);
        let dst = warp.default_uav(4096);
        let put = |ptr: *mut u8, at: usize, words: &[u32]| {
            for (k, w) in words.iter().enumerate() {
                // SAFETY: mapped buffers of 4,096 or 256 bytes; callers stay inside.
                unsafe { (ptr.add(at + k * 4) as *mut u32).write_volatile(*w) };
            }
        };
        // SAFETY: mapped buffers of the sizes made above.
        unsafe {
            std::ptr::write_bytes(a_ptr, 0, 4096);
            std::ptr::write_bytes(b_ptr, 0, 4096);
            std::ptr::write_bytes(budget_ptr, 0, 256);
            std::ptr::write_bytes(filler_ptr, 0xA5, 4096);
            std::ptr::write_bytes(readback_ptr, 0, 4096);
        }
        // Draws in A (kind 0, 16 bytes a record), mesh records in B (kind
        // 10, 12 bytes), a count of 1 in C.
        put(a_ptr, 0, &[3, 1, 0, 0, 0, 5, 0, 0, 4, 2, 0, 0]);
        put(a_ptr, 256, &[5, 1, 7, 9, 0, 0, 0, 0]);
        for r in 0..100 {
            let words = if r == 70 { [2, 3, 0, 0] } else { [1, 1, 0, 0] };
            put(a_ptr, 1024 + r * 16, &words);
        }
        put(b_ptr, 0, &[0, 1, 1]);
        put(b_ptr, 256, &[7, 1, 1, 9, 1, 1]);
        put(b_ptr, 512, &[100_000, 3, 1]);
        put(c_ptr, 0, &[1]);
        // (source, offset, count, kind, stride, records, destination offset,
        // count word): offsets as `crate::indirect_hoist` gives them.
        type Exec<'a> = (
            &'a ID3D12Resource,
            u64,
            Option<(&'a ID3D12Resource, u64)>,
            u32,
            u32,
            u32,
            u32,
            bool,
        );
        let execs: [Exec; 6] = [
            (&a, 0, None, 0, 16, 3, 0, true),
            (&b, 0, None, 10, 12, 1, 64, true),
            (&a, 256, None, 0, 16, 2, 96, true),
            (&b, 256, Some((&c, 0)), 10, 12, 2, 144, true),
            (&a, 1024, None, 0, 16, 100, 192, false),
            (&b, 512, None, 10, 12, 1, 1792, true),
        ];
        // SAFETY: a live buffer.
        let dst_gpu = unsafe { dst.GetGPUVirtualAddress() };
        let mut rows = Vec::new();
        for (src, off, count, kind, stride, records, at, word) in execs {
            let (r, src_gpu, count_gpu) =
                batch_rows(at, (src, off), count, (kind, stride, records), word)
                    .expect("rows of a valid execution");
            rows.extend(r.into_iter().map(|r| ((src_gpu, count_gpu, dst_gpu), r)));
        }
        assert_eq!(rows.len(), 7, "the execution of 100 records takes two rows");
        // The count is asked for with bit 3; bit 2 stays clear.
        assert!(rows.iter().all(|(_, r)| r[4] & 4 == 0));
        assert_eq!(rows.iter().filter(|(_, r)| r[4] & 8 != 0).count(), 5);
        // The destination full of garbage first, so stored counts of 0 show.
        // SAFETY: open list; the buffers are ours, common between submissions.
        unsafe {
            warp.list.CopyBufferRegion(&dst, 0, &filler, 0, 4096);
        }
        warp.submit_and_wait();
        // SAFETY: as above.
        unsafe {
            warp.list.ResourceBarrier(&[transition(
                &dst,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }
        let dispatches = record_batches_with(
            &batch,
            &warp.list,
            &mut rows,
            (table_gpu, table_ptr),
            budget_gpu,
        )
        .expect("recorded");
        assert_eq!(dispatches, 3, "one dispatch per source and count buffer");
        // SAFETY: as above.
        unsafe {
            warp.list.ResourceBarrier(&[transition(
                &dst,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            warp.list.CopyBufferRegion(&readback, 0, &dst, 0, 4096);
            warp.list.ResourceBarrier(&[transition(
                &dst,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        }
        warp.submit_and_wait();
        // SAFETY: the readback buffer, written by the finished copy.
        let word = |at: usize| unsafe { (readback_ptr.add(at) as *const u32).read_volatile() };
        let words = |at: usize, n: usize| (0..n).map(|k| word(at + k * 4)).collect::<Vec<_>>();
        // Draws: the second record empty, the third the last that runs.
        assert_eq!(words(0, 12), [3, 1, 0, 0, 0, 5, 0, 0, 4, 2, 0, 0]);
        assert_eq!(word(48), 3);
        // An empty mesh record: a count of 0, the draw skipped.
        assert_eq!(words(64, 3), [0, 1, 1]);
        assert_eq!(word(80), 0);
        // Payload words kept; the empty last record not counted.
        assert_eq!(words(96, 8), [5, 1, 7, 9, 0, 0, 0, 0]);
        assert_eq!(word(128), 1);
        // The title's count of 1: the second record is not clamped or
        // counted (its slot keeps what was there).
        assert_eq!(words(144, 3), [7, 1, 1]);
        assert_eq!(words(156, 3), [FILL; 3]);
        assert_eq!(word(176), 1);
        // 100 records in two rows, no count stored after them.
        for r in 0..100 {
            let want = if r == 70 { [2, 3, 0, 0] } else { [1, 1, 0, 0] };
            assert_eq!(words(192 + r * 16, 4), want, "record {r}");
        }
        // A mesh record past the most groups: 65,535 of one row.
        assert_eq!(words(1792, 3), [65_535, 1, 1]);
        assert_eq!(word(1808), 1);
        assert_eq!(word(1812), FILL, "nothing past the count");
    }

    /// WARP D3D12 execution test proving:
    /// (a) `countBuffer` with a small count (`3`) and `4,093` garbage tail slots
    ///     (`max = 4096`) does NOT blow `BUDGET` or zero valid dispatches in
    ///     this or subsequent `ExecuteIndirect` calls in the same list,
    /// (b) `src_args` (and `count_buf`) are NOT mutated in-place, and
    /// (c) full `stride` bytes (`stride = 24` > `12`) are copied for active
    ///     records into `dst_args` at offset `0`.
    #[test]
    fn warp_count_buffer_ignores_garbage_tail_and_preserves_source() {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        const KIND_DISPATCH: u32 = 2;
        const STRIDE: u32 = 24; // 6 dwords: 3 dispatch group counts + 3 extra payload dwords
        const MAX: u32 = 4096;
        const ARGS_OFFSET: usize = 64; // non-zero offset with sentinel prefix
        const COUNT_OFFSET_1: usize = 128;
        const COUNT_OFFSET_2: usize = 192;

        let src_bytes = ARGS_OFFSET + (STRIDE as usize) * (MAX as usize) + 64;
        let (src_buf, src_ptr, _) = warp.shared_buffer(src_bytes as u64);
        let (count_buf, count_ptr, _) = warp.shared_buffer(512);
        let (_budget_buf, budget_ptr, budget_gpu) = warp.shared_buffer(256);
        let (_hits_buf, hits_ptr, hits_gpu) = warp.shared_buffer(256);
        let (readback_buf, readback_ptr, _) = warp.shared_buffer((STRIDE * 8) as u64);
        let dst_buf = warp.default_uav(u64::from(STRIDE) * u64::from(MAX));
        let sig = warp.signature(KIND_DISPATCH, STRIDE);

        // Fill the entire source buffer with non-zero sentinel bytes, then
        // populate 3 valid records at `ARGS_OFFSET` and 4,093 huge garbage
        // records in `3..MAX` that would exhaust `BUDGET` ~2,000x over if read.
        let mut initial_src = vec![0xA5u8; src_bytes];
        let write_record = |buf: &mut [u8], idx: usize, words: [u32; 6]| {
            let base = ARGS_OFFSET + idx * (STRIDE as usize);
            for (w, val) in words.into_iter().enumerate() {
                buf[base + w * 4..base + (w + 1) * 4].copy_from_slice(&val.to_le_bytes());
            }
        };
        write_record(
            &mut initial_src,
            0,
            [3, 2, 1, 0x1111_2222, 0x3333_4444, 0x5555_6666],
        );
        write_record(
            &mut initial_src,
            1,
            [5, 1, 1, 0x7777_8888, 0x9999_AAAA, 0xBBBB_CCCC],
        );
        // Record 2 exceeds 65,535 in X -> clamped to (65535, 1, 1).
        write_record(
            &mut initial_src,
            2,
            [100_000, 1, 1, 0xDDDD_EEEE, 0xFFFF_0001, 0x0123_4567],
        );
        for slot in 3..MAX as usize {
            // Each garbage slot would clamp to 65535 * 16 * 1 = 1,048,560 groups
            // (`cost = 67,107,840 ~= BUDGET / 2`), exhausting `BUDGET` immediately!
            write_record(
                &mut initial_src,
                slot,
                [0xFFFF_FFFF, 16, 1, 0xDEAD_BEEF, 0xBAD0_C0DE, slot as u32],
            );
        }

        // Second indirect call's source records (at offset 0 of a second buffer,
        // or later in `count_buf`): put 2 active records + garbage tail in a
        // second range to run back-to-back in the SAME command list.
        let mut initial_count = vec![0x5Au8; 512];
        initial_count[COUNT_OFFSET_1..COUNT_OFFSET_1 + 4].copy_from_slice(&3u32.to_le_bytes());
        initial_count[COUNT_OFFSET_2..COUNT_OFFSET_2 + 4].copy_from_slice(&2u32.to_le_bytes());

        // SAFETY: buffers are mapped with exact capacities above.
        unsafe {
            std::ptr::copy_nonoverlapping(initial_src.as_ptr(), src_ptr, src_bytes);
            std::ptr::copy_nonoverlapping(initial_count.as_ptr(), count_ptr, 512);
            (budget_ptr as *mut u32).write_volatile(0);
            (hits_ptr as *mut u32).write_volatile(0);
            std::ptr::write_bytes(readback_ptr, 0, (STRIDE * 8) as usize);
        }

        // Record Call #1 (`eff_count = 3` out of `MAX = 4096`), copy the first
        // 5 records of `dst_buf` out for inspection, then record Call #2
        // (`eff_count = 2` out of `MAX = 4096`) reusing `dst_buf` in the same list!
        assert!(record_clamp_as(
            &warp.clamp,
            &warp.list,
            (&dst_buf, D3D12_RESOURCE_STATE_COMMON),
            budget_gpu,
            (&src_buf, ARGS_OFFSET as u64),
            Some((&count_buf, COUNT_OFFSET_1 as u64)),
            (KIND_DISPATCH, STRIDE, MAX),
            false,
            None,
        ));
        // SAFETY: open command list, valid worker PSO/root and buffers.
        unsafe {
            warp.list.SetComputeRootSignature(&warp.worker.root);
            warp.list.SetPipelineState(&warp.worker.pso);
            warp.list.SetComputeRootUnorderedAccessView(0, hits_gpu);
            warp.list.ExecuteIndirect(
                &sig,
                MAX,
                &dst_buf,
                0,
                Some(&count_buf),
                COUNT_OFFSET_1 as u64,
            );
        }

        // Snapshot `dst_buf` after Call #1 (copy 5 * STRIDE bytes, then leave
        // `dst_buf` readable as arguments again, as the clamp left it).
        // SAFETY: open command list; the clamp left `dst_buf` in `INDIRECT_ARGUMENT`.
        unsafe {
            warp.list.ResourceBarrier(&[transition(
                &dst_buf,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            warp.list
                .CopyBufferRegion(&readback_buf, 0, &dst_buf, 0, u64::from(STRIDE * 5));
            warp.list.ResourceBarrier(&[transition(
                &dst_buf,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            )]);
        }

        // Call #2 in the SAME command list (`eff_count = 2` -> records 0 and 1:
        // 6 + 5 = 11 groups). Would run empty if Call #1's tail blew `BUDGET`!
        // The scratch buffer goes straight from arguments back to unordered
        // access.
        assert!(record_clamp_as(
            &warp.clamp,
            &warp.list,
            (&dst_buf, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT),
            budget_gpu,
            (&src_buf, ARGS_OFFSET as u64),
            Some((&count_buf, COUNT_OFFSET_2 as u64)),
            (KIND_DISPATCH, STRIDE, MAX),
            false,
            None,
        ));
        // SAFETY: open command list, valid worker PSO/root and buffers.
        unsafe {
            warp.list.SetComputeRootSignature(&warp.worker.root);
            warp.list.SetPipelineState(&warp.worker.pso);
            warp.list.SetComputeRootUnorderedAccessView(0, hits_gpu);
            warp.list.ExecuteIndirect(
                &sig,
                MAX,
                &dst_buf,
                0,
                Some(&count_buf),
                COUNT_OFFSET_2 as u64,
            );
        }

        warp.submit_and_wait();

        // SAFETY: GPU execution finished; read mapped host results.
        let (hits, spent, after_src, after_count, clamped_words) = unsafe {
            let hits = (hits_ptr as *const u32).read_volatile();
            let spent = (budget_ptr as *const u32).read_volatile();
            let after_src = std::slice::from_raw_parts(src_ptr.cast_const(), src_bytes).to_vec();
            let after_count = std::slice::from_raw_parts(count_ptr.cast_const(), 512).to_vec();
            let words = std::slice::from_raw_parts(
                readback_ptr.cast::<u32>().cast_const(),
                (STRIDE as usize / 4) * 5,
            )
            .to_vec();
            (hits, spent, after_src, after_count, words)
        };

        // Call #1: (3*2*1) + (5*1*1) + (65535*1*1) = 65,546 groups.
        // Call #2: (3*2*1) + (5*1*1) = 11 groups.
        let expected_groups = (6 + 5 + 65_535) + (6 + 5);
        assert_eq!(
            hits, expected_groups,
            "valid indirect dispatches must all execute"
        );
        assert_eq!(
            spent,
            expected_groups * 64,
            "budget must reflect only active records below countBuffer"
        );
        assert_eq!(
            after_src, initial_src,
            "src_args must never be mutated in-place"
        );
        assert_eq!(
            after_count, initial_count,
            "count_buf must never be mutated"
        );

        // Check `dst_args` records 0..3: clamped group counts + preserved extra stride words.
        assert_eq!(
            &clamped_words[0..6],
            &[3, 2, 1, 0x1111_2222, 0x3333_4444, 0x5555_6666]
        );
        assert_eq!(
            &clamped_words[6..12],
            &[5, 1, 1, 0x7777_8888, 0x9999_AAAA, 0xBBBB_CCCC]
        );
        assert_eq!(
            &clamped_words[12..18],
            &[65_535, 1, 1, 0xDDDD_EEEE, 0xFFFF_0001, 0x0123_4567]
        );
        // Inactive slot 3 was never copied from `src_args`.
        assert_ne!(clamped_words[21], 0xDEAD_BEEF);
    }

    /// WARP D3D12 test proving `BUDGET` saturates without 32-bit unsigned
    /// wraparound across >64 huge indexed-draw records (`count = None`), while
    /// preserving `StartIndexLocation`, `BaseVertexLocation`,
    /// `StartInstanceLocation`, and custom stride padding, and leaving
    /// `src_args` untouched.
    /// A window of mesh records clamped ahead: the filled ones come out as
    /// they are and are charged, the slots of all ones come out empty and
    /// charge nothing; clamped as single records the same slots are clamped
    /// to the most and spend the budget.
    #[test]
    fn gathered_records_must_fit_the_clamp() {
        // a mesh record 12 bytes wide at a 4-byte offset of a buffer on a 4-byte address
        assert_eq!(gatherable(0x1000, 0x6d71550, (10, 12)), Some(0x6d71550));
        assert_eq!(gatherable(0x1000, 0, (1, 20)), Some(0));
        // not on four bytes, too narrow, too wide, an unknown kind, past 4 GiB
        assert_eq!(gatherable(0x1000, 0x6d71552, (10, 12)), None);
        assert_eq!(gatherable(0x1002, 0x40, (10, 12)), None);
        assert_eq!(gatherable(0x1000, 0x40, (10, 8)), None);
        assert_eq!(gatherable(0x1000, 0x40, (10, GATHER_STRIDE + 4)), None);
        assert_eq!(gatherable(0x1000, 0x40, (7, 12)), None);
        assert_eq!(gatherable(0x1000, 1 << 32, (10, 12)), None);
        assert_eq!(gatherable(0x1000, u64::from(u32::MAX) - 3, (10, 12)), None);
    }

    #[test]
    fn warp_gathered_records_come_out_as_if_clamped_one_by_one() {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        const KIND_MESH: u32 = 10;
        const STRIDE: u32 = 12;
        // Records scattered through a buffer as the title keeps them: 16 to
        // thousands of bytes apart, not in order, one of them twice over
        // the budget's most (65,535 groups), one of all ones (garbage).
        let records: [(u32, [u32; 3]); 7] = [
            (0x3350, [5, 1, 1]),
            (0x0040, [519, 1, 1]),
            (0x0050, [0, 1, 1]),
            (0x7ff0, [70000, 1, 1]),
            (0x1230, [u32::MAX, u32::MAX, u32::MAX]),
            (0x0010, [9, 7, 3]),
            (0x2000, [1, 0, 0]),
        ];
        let total = 0x8000usize;
        let mut src = vec![0x5Au8; total];
        for (at, words) in records {
            for (w, word) in words.into_iter().enumerate() {
                let i = at as usize + w * 4;
                src[i..i + 4].copy_from_slice(&word.to_le_bytes());
            }
        }
        let slots = (GATHER_MOST * STRIDE) as u64;
        let (src_buf, src_ptr, _) = warp.shared_buffer(total as u64);
        let (_table_buf, table_ptr, table_gpu) = warp.shared_buffer(u64::from(GATHER_MOST) * 4);
        let (_budget_buf, budget_ptr, budget_gpu) = warp.shared_buffer(256);
        let (readback_buf, readback_ptr, _) = warp.shared_buffer(slots);
        let dst_buf = warp.default_uav(slots);
        // SAFETY: mapped buffers of these sizes.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), src_ptr, total);
            std::ptr::write_bytes(table_ptr, 0, GATHER_MOST as usize * 4);
            for (i, (at, _)) in records.into_iter().enumerate() {
                (table_ptr as *mut u32).add(i).write_volatile(at);
            }
            std::ptr::write_bytes(budget_ptr, 0, 256);
            std::ptr::write_bytes(readback_ptr, 0xEE, slots as usize);
        }
        assert!(record_gather_as(
            &warp.clamp,
            &warp.list,
            (&dst_buf, D3D12_RESOURCE_STATE_COMMON),
            budget_gpu,
            &src_buf,
            table_gpu,
            (KIND_MESH, STRIDE, records.len() as u32),
        ));
        // SAFETY: an open list; the scratch buffer, which the pass left
        // readable as arguments, is copied for the check.
        unsafe {
            warp.list.ResourceBarrier(&[transition(
                &dst_buf,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            warp.list
                .CopyBufferRegion(&readback_buf, 0, &dst_buf, 0, slots);
        }
        warp.submit_and_wait();
        // SAFETY: the work is done; mapped buffers.
        let (spent, out) = unsafe {
            (
                (budget_ptr as *const u32).read_volatile(),
                std::slice::from_raw_parts(
                    readback_ptr.cast::<u32>().cast_const(),
                    records.len() * 3,
                )
                .to_vec(),
            )
        };
        // Slot i holds record i as the clamp leaves a mesh record clamped
        // alone: the groups bounded to 65,535 and the other two to one; with
        // `VICTORY_INDIRECT_ZERO_GARBAGE=1` a record over that is empty.
        let want: Vec<[u32; 3]> = records
            .iter()
            .map(|(_, w)| {
                if zero_garbage() && (w[0] > 65535 || w[1] > 1 || w[2] > 1) {
                    [0, 0, 0]
                } else {
                    [w[0].min(65535), w[1].min(1), w[2].min(1)]
                }
            })
            .collect();
        for (i, want) in want.iter().enumerate() {
            assert_eq!(
                &out[i * 3..i * 3 + 3],
                want,
                "slot {i} (the record at {:#x})",
                records[i].0
            );
        }
        let charged: u32 = want.iter().map(|w| w[0] * w[1] * w[2] * 128).sum();
        assert_eq!(spent, charged, "each record charged once, as clamped alone");
        // The source is read only.
        // SAFETY: a mapped buffer.
        assert_eq!(
            unsafe { std::slice::from_raw_parts(src_ptr.cast_const(), total) },
            &src[..]
        );
    }

    #[test]
    fn warp_window_leaves_unfilled_slots_empty_and_uncharged() {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        const KIND_MESH: u32 = 10;
        const STRIDE: u32 = 32;
        const RECORDS: u32 = 16;
        let filled = [5u32, 0, 519];
        let total = (STRIDE * RECORDS) as usize;
        let mut src = vec![0xffu8; total];
        for (i, groups) in filled.into_iter().enumerate() {
            let words = [groups, 1, 1, 0xAB00 + i as u32];
            for (w, word) in words.into_iter().enumerate() {
                let at = i * STRIDE as usize + w * 4;
                src[at..at + 4].copy_from_slice(&word.to_le_bytes());
            }
        }
        for ahead in [true, false] {
            let (src_buf, src_ptr, _) = warp.shared_buffer(total as u64);
            let (_budget_buf, budget_ptr, budget_gpu) = warp.shared_buffer(256);
            let (readback_buf, readback_ptr, _) = warp.shared_buffer(total as u64);
            let dst_buf = warp.default_uav(total as u64);
            // SAFETY: mapped buffers of these sizes.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), src_ptr, total);
                std::ptr::write_bytes(budget_ptr, 0, 256);
                std::ptr::write_bytes(readback_ptr, 0, total);
            }
            assert!(record_clamp_as(
                &warp.clamp,
                &warp.list,
                (&dst_buf, D3D12_RESOURCE_STATE_COMMON),
                budget_gpu,
                (&src_buf, 0),
                None,
                (KIND_MESH, STRIDE, RECORDS),
                ahead,
                None,
            ));
            // SAFETY: an open list; the scratch buffer, which the clamp left
            // readable as arguments, is copied for the check.
            unsafe {
                warp.list.ResourceBarrier(&[transition(
                    &dst_buf,
                    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                warp.list
                    .CopyBufferRegion(&readback_buf, 0, &dst_buf, 0, total as u64);
            }
            warp.submit_and_wait();
            // SAFETY: the work is done; mapped buffers.
            let (spent, largest, out) = unsafe {
                (
                    (budget_ptr as *const u32).read_volatile(),
                    (budget_ptr as *const u32).add(1).read_volatile(),
                    std::slice::from_raw_parts(readback_ptr.cast::<u32>().cast_const(), total / 4)
                        .to_vec(),
                )
            };
            for (i, groups) in filled.into_iter().enumerate() {
                let rec = &out[i * 8..i * 8 + 4];
                assert_eq!(
                    rec,
                    [
                        groups,
                        u32::from(groups > 0).max(1).min(1),
                        1,
                        0xAB00 + i as u32
                    ],
                    "filled record {i}, ahead {ahead}"
                );
            }
            let charged_filled = (5 + 519) * 128;
            if ahead {
                for i in filled.len()..RECORDS as usize {
                    assert_eq!(
                        out[i * 8..i * 8 + 3],
                        [0, 0, 0],
                        "unfilled slot {i} must come out empty"
                    );
                    assert_eq!(
                        out[i * 8 + 3],
                        u32::MAX,
                        "the words after the record are copied as they are"
                    );
                }
                assert_eq!(spent, charged_filled, "unfilled slots charge nothing");
                assert_eq!(largest, 519, "and are not counted as asked for");
            } else if zero_garbage() {
                // `VICTORY_INDIRECT_ZERO_GARBAGE=1`: the unfilled (all ones)
                // slots are empty whether or not ahead of their draw.
                for i in filled.len()..RECORDS as usize {
                    assert_eq!(
                        out[i * 8..i * 8 + 3],
                        [0, 0, 0],
                        "unfilled slot {i} must come out empty"
                    );
                }
                assert_eq!(spent, charged_filled, "unfilled slots charge nothing");
                assert_eq!(largest, 519, "and are not counted as asked for");
            } else {
                // Thirteen slots at 65,535 groups: sixteen would be all of it.
                assert_eq!(
                    spent,
                    charged_filled + 13 * 65535 * 128,
                    "clamped one by one, each slot is charged the most"
                );
                assert_eq!(largest, u32::MAX);
            }
        }
    }

    #[test]
    fn warp_budget_saturates_without_wraparound_and_preserves_draw_fields() {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        const KIND_INDEXED: u32 = 1;
        const STRIDE: u32 = 24; // 5 indexed-draw words + 1 trailing custom word
        const RECORDS: u32 = 128; // 2 waves of 64: old InterlockedAdd wrapped 2^32 at 64!
        const BUDGET_CAP: u32 = 1 << 27;

        let total_bytes = (STRIDE * RECORDS) as usize;
        let (src_buf, src_ptr, _) = warp.shared_buffer(total_bytes as u64);
        let (_budget_buf, budget_ptr, budget_gpu) = warp.shared_buffer(256);
        let (readback_buf, readback_ptr, _) = warp.shared_buffer(total_bytes as u64);
        let dst_buf = warp.default_uav(total_bytes as u64);

        let mut initial_src = vec![0u8; total_bytes];
        for i in 0..RECORDS as usize {
            // The first record is no draw (2^24 indices): it runs empty
            // and charges nothing.
            let words: [u32; 6] = [
                if i == 0 { 1 << 24 } else { 1 << 22 }, // IndexCount
                if i == 0 { 1 } else { u32::MAX }, // InstanceCount -> clamps to 16 (cost = 1 << 26)
                1000 + i as u32,                   // StartIndexLocation
                (-200i32 + i as i32) as u32,       // BaseVertexLocation
                5000 + i as u32,                   // StartInstanceLocation
                0xCAFE_0000 | (i as u32),          // Extra stride word
            ];
            let base = i * (STRIDE as usize);
            for (w, val) in words.into_iter().enumerate() {
                initial_src[base + w * 4..base + (w + 1) * 4].copy_from_slice(&val.to_le_bytes());
            }
        }

        // SAFETY: mapped buffers have sufficient capacity.
        unsafe {
            std::ptr::copy_nonoverlapping(initial_src.as_ptr(), src_ptr, total_bytes);
            (budget_ptr as *mut u32).write_volatile(0);
            std::ptr::write_bytes(readback_ptr, 0, total_bytes);
        }

        assert!(record_clamp_as(
            &warp.clamp,
            &warp.list,
            (&dst_buf, D3D12_RESOURCE_STATE_COMMON),
            budget_gpu,
            (&src_buf, 0),
            None,
            (KIND_INDEXED, STRIDE, RECORDS),
            false,
            None,
        ));

        // SAFETY: open command list; copy clamped scratch buffer (left
        // readable as arguments) for verification.
        unsafe {
            warp.list.ResourceBarrier(&[transition(
                &dst_buf,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            warp.list
                .CopyBufferRegion(&readback_buf, 0, &dst_buf, 0, total_bytes as u64);
        }
        warp.submit_and_wait();

        // SAFETY: GPU work completed.
        let (spent, after_src, out_words) = unsafe {
            let spent = (budget_ptr as *const u32).read_volatile();
            let after_src = std::slice::from_raw_parts(src_ptr.cast_const(), total_bytes).to_vec();
            let out_words = std::slice::from_raw_parts(
                readback_ptr.cast::<u32>().cast_const(),
                total_bytes / 4,
            )
            .to_vec();
            (spent, after_src, out_words)
        };

        assert_eq!(
            spent, BUDGET_CAP,
            "budget must saturate at BUDGET without wrapping"
        );
        assert_eq!(after_src, initial_src, "src_args must remain untouched");

        let mut kept = 0usize;
        let mut kept_first = 0usize;
        let mut zeroed = 0usize;
        for i in 0..RECORDS as usize {
            let rec = &out_words[i * 6..(i + 1) * 6];
            if rec[0] == (1 << 22) && rec[1] == 16 {
                // Each group of 64 charges the budget once and groups run in
                // no set order: the first two real draws of whichever group
                // charged first fit (1 and 2, record 0 being no draw; or 64
                // and 65).
                assert!(
                    matches!(i, 1 | 2 | 64 | 65),
                    "the first two real draws of a group fit the budget (kept {i})"
                );
                assert!(
                    kept == 0 || i == kept_first + 1,
                    "both kept draws are from the same group (kept {kept_first} and {i})"
                );
                kept_first = i;
                kept += 1;
            } else {
                assert_eq!((rec[0], rec[1]), (0, 0), "excess draw must be zeroed");
                zeroed += 1;
            }
            assert_eq!(rec[2], 1000 + i as u32);
            assert_eq!(rec[3], (-200i32 + i as i32) as u32);
            assert_eq!(rec[4], 5000 + i as u32);
            assert_eq!(rec[5], 0xCAFE_0000 | (i as u32));
        }
        assert_eq!((kept, zeroed), (2, (RECORDS as usize) - 2));
    }

    /// Exercises `HostList::indirect_scratch`, `bound`, the scratch buffer's
    /// tracked state, `Host::execute`, and `HostList::reset` end-to-end on
    /// the host device.
    #[test]
    fn gpu_host_list_reuses_and_grows_scratch_across_submissions() {
        let Some(host) = super::host() else {
            return;
        };
        // What earlier tests left in the debug layer's queue, if it is on.
        let _ = host.log_messages();
        let Ok(list) = host.new_list() else {
            return;
        };
        let Some((src_buf, src_ptr)) = host.shared_buffer(256 << 10) else {
            return;
        };
        let Some((count_buf, count_ptr)) = host.shared_buffer(256) else {
            return;
        };
        // SAFETY: mapped host buffers.
        unsafe {
            std::ptr::write_bytes(src_ptr, 0x7F, 256 << 10);
            (count_ptr as *mut u32).write_volatile(2);
        }

        let args = D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT;
        // First two calls fit inside the initial 64 KiB scratch buffer and
        // must reuse the exact same `ID3D12Resource`, which stays readable
        // as arguments between them.
        let b1 = bound(&list, (&src_buf, 0), Some((&count_buf, 0)), (0, 16, 64))
            .unwrap()
            .0;
        assert_eq!(
            list.indirect_state(&b1),
            args,
            "a clamp leaves the scratch readable as arguments"
        );
        let b2 = bound(&list, (&src_buf, 64), Some((&count_buf, 0)), (1, 20, 128))
            .unwrap()
            .0;
        assert_eq!(
            b1.as_raw(),
            b2.as_raw(),
            "scratch buffer within capacity must be reused"
        );
        assert_eq!(list.indirect_state(&b2), args);

        // A call needing >64 KiB grows the scratch buffer mid-list while keeping
        // `b1` alive until reset. The new buffer starts out common.
        let grown = list.indirect_scratch(5000 * 20).unwrap();
        assert_eq!(
            list.indirect_state(&grown),
            D3D12_RESOURCE_STATE_COMMON,
            "a new scratch buffer is common"
        );
        let b3 = bound(&list, (&src_buf, 0), Some((&count_buf, 0)), (1, 20, 5000))
            .unwrap()
            .0;
        assert_eq!(b3.as_raw(), grown.as_raw());
        assert_ne!(
            b3.as_raw(),
            b1.as_raw(),
            "larger request must grow scratch buffer"
        );
        assert_eq!(list.indirect_state(&b3), args);
        assert_eq!(
            list.indirect_state(&b1),
            D3D12_RESOURCE_STATE_COMMON,
            "the replaced buffer went back to common"
        );

        list.close();
        // With the debug layer on (`VICTORY_D3D12_DEBUG=1`, diagnostics):
        // every barrier recorded named the state the buffer was in. Read
        // before the submission, which moves the messages to the log.
        assert_eq!(host.log_messages(), None, "the debug layer found an error");
        host.execute(&[&list]);
        list.reset();

        // After reset, requests up to the grown high-water mark reuse `b3` with
        // zero new allocations; the buffer decayed to common when the
        // submission ran.
        assert_eq!(
            list.indirect_state(&b3),
            D3D12_RESOURCE_STATE_COMMON,
            "a reset list starts with a common scratch buffer"
        );
        let b4 = bound(&list, (&src_buf, 0), Some((&count_buf, 0)), (1, 20, 4096))
            .unwrap()
            .0;
        assert_eq!(
            b4.as_raw(),
            b3.as_raw(),
            "grown scratch buffer must persist across reset"
        );
        assert_eq!(list.indirect_state(&b4), args);
        list.close();
        assert_eq!(host.log_messages(), None, "the debug layer found an error");
        host.execute(&[&list]);
        list.reset();
    }

    /// A group charges its records in lane order: with 300 left of the
    /// budget, the first draw (100) fits, the second (250) does not and
    /// takes the rest, and the ones after it run empty. (Racing for the
    /// word record by record, which of them fitted was up to the GPU.)
    #[test]
    fn warp_a_group_charges_its_records_in_lane_order() {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        const KIND_DRAW: u32 = 0;
        const STRIDE: u32 = 16;
        const BUDGET_CAP: u32 = 1 << 27;
        let counts = [100u32, 250, 50, 100];
        let total = counts.len() * STRIDE as usize;
        let (src_buf, src_ptr, _) = warp.shared_buffer(total as u64);
        let (_budget_buf, budget_ptr, budget_gpu) = warp.shared_buffer(256);
        let (readback_buf, readback_ptr, _) = warp.shared_buffer(total as u64);
        let dst_buf = warp.default_uav(total as u64);
        // SAFETY: mapped buffers of these sizes.
        unsafe {
            for (i, &count) in counts.iter().enumerate() {
                let words = [count, 1, 7, 9];
                std::ptr::copy_nonoverlapping(
                    words.as_ptr().cast::<u8>(),
                    src_ptr.add(i * STRIDE as usize),
                    16,
                );
            }
            std::ptr::write_bytes(budget_ptr, 0, 256);
            (budget_ptr as *mut u32).write_volatile(BUDGET_CAP - 300);
        }
        assert!(record_clamp_as(
            &warp.clamp,
            &warp.list,
            (&dst_buf, D3D12_RESOURCE_STATE_COMMON),
            budget_gpu,
            (&src_buf, 0),
            None,
            (KIND_DRAW, STRIDE, counts.len() as u32),
            false,
            None,
        ));
        // SAFETY: an open list; the clamped records are copied for the check.
        unsafe {
            warp.list.ResourceBarrier(&[transition(
                &dst_buf,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            warp.list
                .CopyBufferRegion(&readback_buf, 0, &dst_buf, 0, total as u64);
        }
        warp.submit_and_wait();
        // SAFETY: the work is done; mapped buffers.
        let (spent, out) = unsafe {
            (
                (budget_ptr as *const u32).read_volatile(),
                std::slice::from_raw_parts(readback_ptr.cast::<u32>().cast_const(), total / 4)
                    .to_vec(),
            )
        };
        assert_eq!(out[0..4], [100, 1, 7, 9], "the first record fits");
        for i in 1..counts.len() {
            assert_eq!(out[i * 4..i * 4 + 4], [0, 0, 7, 9], "record {i} runs empty");
        }
        assert_eq!(
            spent, BUDGET_CAP,
            "the record that did not fit took the rest"
        );
    }

    /// A control for the test below: with the debug layer live, a barrier
    /// that names the wrong state before is reported. Run with
    /// `VICTORY_D3D12_DEBUG=1` in a diagnostics build; skipped otherwise.
    /// Ends the process through the host's failure path (the list does not
    /// close), which names the debug layer's message: proof enough, so run
    /// on demand (`--ignored`). 2026-11-27: it named "Before and after
    /// states must be different".
    #[test]
    #[ignore]
    fn gpu_debug_layer_reports_a_wrong_barrier() {
        let Some(host) = super::host() else {
            return;
        };
        if !host.debug_live() {
            return;
        }
        let Ok(list) = host.new_list() else {
            return;
        };
        let _ = host.log_messages();
        let Some(buffer) = host.uav_buffer(64 << 10) else {
            return;
        };
        // SAFETY: an open list and a live buffer; a transition to the state
        // it names as before, on purpose (always invalid).
        unsafe {
            list.list.ResourceBarrier(&[transition(
                &buffer,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }
        list.close();
        host.execute(&[&list]);
        list.reset();
        assert!(
            host.log_messages().is_some(),
            "the debug layer said nothing of a wrong barrier"
        );
    }

    /// `VICTORY_CLAMP_RING`: two clamps of one recording go to stretches of
    /// their own of one scratch buffer, and both executions read their
    /// record there (two groups run); the debug layer finds no error in the
    /// enhanced barriers or the buffer's promotions.
    #[test]
    fn gpu_clamp_ring_gives_each_clamp_its_own_stretch() {
        let Some(host) = super::host() else {
            return;
        };
        let Ok(list) = host.new_list() else {
            return;
        };
        // Asked for, the debug layer must be live, or "no message" proves
        // nothing (it was missing from this PC until 2026-11-27).
        if std::env::var_os("VICTORY_D3D12_DEBUG").is_some() {
            assert!(
                host.debug_live(),
                "VICTORY_D3D12_DEBUG set but no debug layer messages can be read"
            );
        }
        crate::clamp_ring::FORCE.store(true, std::sync::atomic::Ordering::Relaxed);
        if !crate::clamp_ring::active(&list) {
            crate::clamp_ring::FORCE.store(false, std::sync::atomic::Ordering::Relaxed);
            return;
        }
        let _ = host.log_messages();
        let worker = compile_cs(&host.device, WORKER_CS).expect("worker shader must compile");
        const KIND_DISPATCH: u32 = 2;
        const STRIDE: u32 = 12;
        let signature = {
            let arg = D3D12_INDIRECT_ARGUMENT_DESC {
                Type: D3D12_INDIRECT_ARGUMENT_TYPE(KIND_DISPATCH as i32),
                ..Default::default()
            };
            let desc = D3D12_COMMAND_SIGNATURE_DESC {
                ByteStride: STRIDE,
                NumArgumentDescs: 1,
                pArgumentDescs: &arg,
                NodeMask: 0,
            };
            let mut sig: Option<ID3D12CommandSignature> = None;
            // SAFETY: a valid single-argument command signature description.
            unsafe {
                host.device
                    .CreateCommandSignature(&desc, None::<&ID3D12RootSignature>, &mut sig)
                    .unwrap();
            }
            sig.unwrap()
        };
        let Some((one, one_ptr)) = host.shared_buffer(u64::from(STRIDE)) else {
            return;
        };
        let Some((hits_buf, hits_ptr)) = host.shared_buffer(256) else {
            return;
        };
        // SAFETY: mapped buffers of these sizes; nothing runs yet.
        unsafe {
            std::ptr::copy_nonoverlapping([1u32, 1, 1].as_ptr().cast::<u8>(), one_ptr, 12);
            std::ptr::write_bytes(hits_ptr, 0, 256);
        }
        // SAFETY: a live buffer.
        let hits_gpu = unsafe { hits_buf.GetGPUVirtualAddress() };
        let mut places = Vec::new();
        for _ in 0..2 {
            let (scratch, at) = bound(&list, (&one, 0), None, (KIND_DISPATCH, STRIDE, 1)).unwrap();
            // SAFETY: an open list; the worker's root signature and
            // pipeline; buffers the test holds until the list has run.
            unsafe {
                list.list.SetComputeRootSignature(&worker.root);
                list.list.SetPipelineState(&worker.pso);
                list.list.SetComputeRootUnorderedAccessView(0, hits_gpu);
                list.list
                    .ExecuteIndirect(&signature, 1, &scratch, at, None, 0);
            }
            places.push((scratch.as_raw() as usize, at));
        }
        crate::clamp_ring::FORCE.store(false, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(places[0].0, places[1].0, "one scratch buffer");
        assert_ne!(
            places[0].1, places[1].1,
            "a stretch of its own for each clamp"
        );
        list.close();
        assert_eq!(host.log_messages(), None, "the debug layer found an error");
        host.execute(&[&list]);
        list.reset();
        // SAFETY: the list has run; a mapped buffer.
        let hits = unsafe { (hits_ptr as *const u32).read_volatile() };
        assert_eq!(hits, 2, "both executions read their own clamped record");
    }

    /// The list's budget starts empty at each submission, wherever it
    /// lives (the card's copy is zeroed in the list): a recording whose
    /// clamps spend all of it is followed, after the reset, by one whose
    /// small record still runs.
    #[test]
    fn gpu_host_list_budget_starts_empty_at_each_submission() {
        let Some(host) = super::host() else {
            return;
        };
        let Ok(list) = host.new_list() else {
            return;
        };
        let _ = host.log_messages();
        let worker = compile_cs(&host.device, WORKER_CS).expect("worker shader must compile");
        const KIND_DISPATCH: u32 = 2;
        const STRIDE: u32 = 12;
        let signature = {
            let arg = D3D12_INDIRECT_ARGUMENT_DESC {
                Type: D3D12_INDIRECT_ARGUMENT_TYPE(KIND_DISPATCH as i32),
                ..Default::default()
            };
            let desc = D3D12_COMMAND_SIGNATURE_DESC {
                ByteStride: STRIDE,
                NumArgumentDescs: 1,
                pArgumentDescs: &arg,
                NodeMask: 0,
            };
            let mut sig: Option<ID3D12CommandSignature> = None;
            // SAFETY: a valid single-argument command signature description.
            unsafe {
                host.device
                    .CreateCommandSignature(&desc, None::<&ID3D12RootSignature>, &mut sig)
                    .unwrap();
            }
            sig.unwrap()
        };
        // Three records of 65,535 x 16 groups: about half the budget each.
        let Some((big, big_ptr)) = host.shared_buffer(3 * u64::from(STRIDE)) else {
            return;
        };
        let Some((small, small_ptr)) = host.shared_buffer(u64::from(STRIDE)) else {
            return;
        };
        let Some((hits_buf, hits_ptr)) = host.shared_buffer(256) else {
            return;
        };
        // SAFETY: mapped buffers of these sizes; nothing runs yet.
        unsafe {
            for i in 0..3 {
                let words = [65535u32, 16, 1];
                std::ptr::copy_nonoverlapping(
                    words.as_ptr().cast::<u8>(),
                    big_ptr.add(i * STRIDE as usize),
                    12,
                );
            }
            std::ptr::copy_nonoverlapping([1u32, 1, 1].as_ptr().cast::<u8>(), small_ptr, 12);
            std::ptr::write_bytes(hits_ptr, 0, 256);
        }
        // SAFETY: a live buffer.
        let hits_gpu = unsafe { hits_buf.GetGPUVirtualAddress() };
        for round in 0..2 {
            // Spends the budget (clamped, not executed), then one group.
            bound(&list, (&big, 0), None, (KIND_DISPATCH, STRIDE, 3))
                .unwrap()
                .0;
            let scratch = bound(&list, (&small, 0), None, (KIND_DISPATCH, STRIDE, 1))
                .unwrap()
                .0;
            // SAFETY: an open list; the worker's root signature and
            // pipeline; buffers the test holds until the list has run.
            unsafe {
                list.list.SetComputeRootSignature(&worker.root);
                list.list.SetPipelineState(&worker.pso);
                list.list.SetComputeRootUnorderedAccessView(0, hits_gpu);
                list.list
                    .ExecuteIndirect(&signature, 1, &scratch, 0, None, 0);
            }
            list.close();
            assert_eq!(host.log_messages(), None, "the debug layer found an error");
            host.execute(&[&list]);
            list.reset();
            // SAFETY: the list has run; a mapped buffer.
            let hits = unsafe { (hits_ptr as *const u32).read_volatile() };
            // The small record comes after the big ones spent the budget:
            // it runs empty, in every round alike (none carries over).
            assert_eq!(
                hits, 0,
                "round {round}: the spent budget empties the record after it"
            );
        }
        // A recording with only the small record: the budget is empty
        // again, so it runs.
        let scratch = bound(&list, (&small, 0), None, (KIND_DISPATCH, STRIDE, 1))
            .unwrap()
            .0;
        // SAFETY: as above.
        unsafe {
            list.list.SetComputeRootSignature(&worker.root);
            list.list.SetPipelineState(&worker.pso);
            list.list.SetComputeRootUnorderedAccessView(0, hits_gpu);
            list.list
                .ExecuteIndirect(&signature, 1, &scratch, 0, None, 0);
        }
        list.close();
        assert_eq!(host.log_messages(), None, "the debug layer found an error");
        host.execute(&[&list]);
        list.reset();
        // SAFETY: the list has run; a mapped buffer.
        let hits = unsafe { (hits_ptr as *const u32).read_volatile() };
        assert_eq!(hits, 1, "the budget starts empty at the next submission");
    }

    /// The window check: a record nothing wrote since its window clamped
    /// it compares equal; one written on the card after the window's clamp
    /// (an untracked writer) is found, and named as the window had it and
    /// as it is now.
    #[test]
    fn gpu_host_list_window_check_finds_a_record_written_under_its_window() {
        let Some(host) = super::host() else {
            return;
        };
        let Ok(list) = host.new_list() else {
            return;
        };
        let _ = host.log_messages();
        const KIND_DISPATCH: u32 = 2;
        const STEP: u32 = 32;
        let records = [[3u32, 1, 1], [5, 1, 1], [7, 1, 1], [9, 1, 1]];
        let total = records.len() * STEP as usize;
        let (Some((src, src_ptr)), Some((patch, patch_ptr))) =
            (host.shared_buffer(total as u64), host.shared_buffer(64))
        else {
            return;
        };
        // SAFETY: mapped buffers of these sizes; nothing runs yet.
        unsafe {
            std::ptr::write_bytes(src_ptr, 0, total);
            for (i, words) in records.iter().enumerate() {
                std::ptr::copy_nonoverlapping(
                    words.as_ptr().cast::<u8>(),
                    src_ptr.add(i * STEP as usize),
                    12,
                );
            }
            std::ptr::copy_nonoverlapping([11u32, 2, 1].as_ptr().cast::<u8>(), patch_ptr, 12);
        }
        let spec = (KIND_DISPATCH, STEP, records.len() as u32);
        let scratch = bound_ahead(&list, (&src, 0), spec).unwrap().0;
        // Record 0: nothing wrote it.
        assert!(check_hit(
            &list,
            (&src, 0),
            (KIND_DISPATCH, STEP),
            &scratch,
            0
        ));
        // Record 1 is written on the card after the window's clamp.
        let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        // SAFETY: an open list; `src` was read by the clamp (promoted to a
        // shader read), `patch` is common; both live until the list has run.
        unsafe {
            list.list
                .ResourceBarrier(&[transition(&src, read, D3D12_RESOURCE_STATE_COPY_DEST)]);
            list.list
                .CopyBufferRegion(&src, u64::from(STEP), &patch, 0, 12);
            list.list
                .ResourceBarrier(&[transition(&src, D3D12_RESOURCE_STATE_COPY_DEST, read)]);
        }
        let at = u64::from(STEP);
        assert!(check_hit(
            &list,
            (&src, at),
            (KIND_DISPATCH, STEP),
            &scratch,
            at
        ));
        list.close();
        assert_eq!(host.log_messages(), None, "the debug layer found an error");
        host.execute(&[&list]);
        let (checked, differed, window, fresh) = list.window_check().unwrap().take();
        list.reset();
        assert_eq!(
            (checked, differed),
            (2, 1),
            "two checks, the written record differs"
        );
        assert_eq!(window[..3], [5, 1, 1], "as the window clamped it");
        assert_eq!(fresh[..3], [11, 2, 1], "as it is now");
    }

    /// Records the dispatch records `groups` (three words each, `step`
    /// bytes apart, the rest of each record ones) into a fresh mapped
    /// buffer of `warp`'s device.
    fn dispatch_records(warp: &WarpHarness, groups: &[u32], step: u32) -> ID3D12Resource {
        let total = groups.len() * step as usize;
        let (buffer, ptr, _) = warp.shared_buffer(total as u64);
        let mut bytes = vec![0xffu8; total];
        for (i, &g) in groups.iter().enumerate() {
            for (w, word) in [g, 1, 1].into_iter().enumerate() {
                let at = i * step as usize + w * 4;
                bytes[at..at + 4].copy_from_slice(&word.to_le_bytes());
            }
        }
        // SAFETY: the mapping holds `total` bytes.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, total) };
        buffer
    }

    /// Two windows in one list, as `crate::draw` records them: each clamps
    /// its records ahead, then one execution per record reads the scratch
    /// buffer with no barrier between them; the second clamp moves the
    /// scratch buffer straight from arguments back to unordered access.
    /// Every record runs once, with the group count it asked for.
    #[test]
    fn warp_window_executions_read_their_records_with_no_barrier_between() {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        const KIND_DISPATCH: u32 = 2;
        // The title names 12 bytes and keeps its records 32 apart.
        const STRIDE: u32 = 12;
        const STEP: u32 = 32;
        let windows: [&[u32]; 2] = [&[1, 2, 3, 4], &[10, 11, 12, 13]];
        let sources: Vec<ID3D12Resource> = windows
            .iter()
            .map(|g| dispatch_records(&warp, g, STEP))
            .collect();
        let (_budget_buf, budget_ptr, budget_gpu) = warp.shared_buffer(256);
        let (_hits_buf, hits_ptr, hits_gpu) = warp.shared_buffer(256);
        let dst_buf = warp.default_uav(u64::from(STEP) * 4);
        let sig = warp.signature(KIND_DISPATCH, STRIDE);
        // SAFETY: mapped buffers of these sizes.
        unsafe {
            std::ptr::write_bytes(budget_ptr, 0, 256);
            std::ptr::write_bytes(hits_ptr, 0, 256);
        }
        let mut state = D3D12_RESOURCE_STATE_COMMON;
        for (groups, src) in windows.iter().zip(&sources) {
            assert!(record_clamp_as(
                &warp.clamp,
                &warp.list,
                (&dst_buf, state),
                budget_gpu,
                (src, 0),
                None,
                (KIND_DISPATCH, STEP, groups.len() as u32),
                true,
                None,
            ));
            state = D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT;
            // SAFETY: an open list; the worker's root signature and
            // pipeline; the scratch buffer is readable as arguments.
            unsafe {
                warp.list.SetComputeRootSignature(&warp.worker.root);
                warp.list.SetPipelineState(&warp.worker.pso);
                warp.list.SetComputeRootUnorderedAccessView(0, hits_gpu);
                for i in 0..groups.len() as u64 {
                    warp.list
                        .ExecuteIndirect(&sig, 1, &dst_buf, i * u64::from(STEP), None, 0);
                }
            }
        }
        warp.submit_and_wait();
        // SAFETY: the work is done; mapped buffers.
        let (hits, spent) = unsafe {
            (
                (hits_ptr as *const u32).read_volatile(),
                (budget_ptr as *const u32).read_volatile(),
            )
        };
        let expected: u32 = windows.iter().flat_map(|g| g.iter()).sum();
        assert_eq!(hits, expected, "every record of both windows runs once");
        assert_eq!(spent, expected * 64, "and is charged what it asked for");
    }

    /// The windows of `warp_window_executions_read_their_records_with_no_barrier_between`
    /// through a host list (`bound_ahead`, the list's tracked scratch state,
    /// `Host::execute`), twice: on the first recording the scratch buffer
    /// starts common, on the second (after the reset) it starts common
    /// again. With the debug layer on (`VICTORY_D3D12_DEBUG=1` in a
    /// diagnostics build) no barrier names a state the buffer is not in.
    #[test]
    fn gpu_host_list_window_executions_need_no_barrier_of_their_own() {
        let Some(host) = super::host() else {
            return;
        };
        // What earlier tests left in the debug layer's queue, if it is on.
        let _ = host.log_messages();
        let Ok(list) = host.new_list() else {
            return;
        };
        let worker = compile_cs(&host.device, WORKER_CS).expect("worker shader must compile");
        const KIND_DISPATCH: u32 = 2;
        const STRIDE: u32 = 12;
        const STEP: u32 = 32;
        let signature = {
            let arg = D3D12_INDIRECT_ARGUMENT_DESC {
                Type: D3D12_INDIRECT_ARGUMENT_TYPE(KIND_DISPATCH as i32),
                ..Default::default()
            };
            let desc = D3D12_COMMAND_SIGNATURE_DESC {
                ByteStride: STRIDE,
                NumArgumentDescs: 1,
                pArgumentDescs: &arg,
                NodeMask: 0,
            };
            let mut sig: Option<ID3D12CommandSignature> = None;
            // SAFETY: a valid single-argument command signature description.
            unsafe {
                host.device
                    .CreateCommandSignature(&desc, None::<&ID3D12RootSignature>, &mut sig)
                    .unwrap();
            }
            sig.unwrap()
        };
        let windows: [&[u32]; 2] = [&[1, 2, 3, 4], &[10, 11, 12, 13]];
        let mut sources = Vec::new();
        for groups in windows {
            let total = groups.len() * STEP as usize;
            let Some((buffer, ptr)) = host.shared_buffer(total as u64) else {
                return;
            };
            let mut bytes = vec![0xffu8; total];
            for (i, &g) in groups.iter().enumerate() {
                for (w, word) in [g, 1, 1].into_iter().enumerate() {
                    let at = i * STEP as usize + w * 4;
                    bytes[at..at + 4].copy_from_slice(&word.to_le_bytes());
                }
            }
            // SAFETY: the mapping holds `total` bytes.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, total) };
            sources.push(buffer);
        }
        let Some((hits_buf, hits_ptr)) = host.shared_buffer(256) else {
            return;
        };
        let expected: u32 = windows.iter().flat_map(|g| g.iter()).sum();
        // SAFETY: a live buffer.
        let hits_gpu = unsafe { hits_buf.GetGPUVirtualAddress() };
        for _ in 0..2 {
            // SAFETY: the mapping holds 256 bytes; nothing runs.
            unsafe { std::ptr::write_bytes(hits_ptr, 0, 256) };
            for (groups, src) in windows.iter().zip(&sources) {
                let spec = (KIND_DISPATCH, STEP, groups.len() as u32);
                let scratch = bound_ahead(&list, (src, 0), spec).unwrap().0;
                assert_eq!(
                    list.indirect_state(&scratch),
                    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
                );
                // SAFETY: an open list; the worker's root signature and
                // pipeline; buffers the test holds until the list has run.
                unsafe {
                    list.list.SetComputeRootSignature(&worker.root);
                    list.list.SetPipelineState(&worker.pso);
                    list.list.SetComputeRootUnorderedAccessView(0, hits_gpu);
                    for i in 0..groups.len() as u64 {
                        let at = i * u64::from(STEP);
                        list.list
                            .ExecuteIndirect(&signature, 1, &scratch, at, None, 0);
                    }
                }
            }
            list.close();
            // With the debug layer on: nothing it objects to was recorded.
            // Read before the submission, which moves the messages to the log.
            assert_eq!(host.log_messages(), None, "the debug layer found an error");
            host.execute(&[&list]);
            list.reset();
            // SAFETY: the list has run; a mapped buffer.
            let hits = unsafe { (hits_ptr as *const u32).read_volatile() };
            assert_eq!(hits, expected, "every record of both windows runs once");
        }
    }
}

/// The benchmark of the clamp and its barriers (ignored by default).
#[cfg(test)]
mod bench;

/// What one small draw costs this card, bare and with one thing changed
/// between every two draws: a measurement, not a check (it asserts only
/// that the card answered). The timing run of the lit scene (run 187) has
/// some 11,000 small commands a frame at 5 to 16 microseconds each, and no
/// log says whether that is what we put around a command or what the card
/// takes for one. Each variant here is 10,000 one-triangle draws into a
/// 2560x1440 target, timed on the card by one pair of timestamps around
/// the whole batch (not one per command, which would time the stamps).
///
/// Run by name, no game needed:
/// `cargo test -p victory-gpu --release -- --ignored bare_command_cost --nocapture`
#[cfg(test)]
mod bare_cost {
    use windows::Win32::Foundation::{HANDLE, RECT};
    use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_12_0, D3D_PRIMITIVE_TOPOLOGY};
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::Graphics::Dxgi::*;
    use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
    use windows::core::{Interface, s};

    use crate::host::{compile, transition};

    /// Draws in a batch.
    const DRAWS: u32 = 10_000;
    const WIDTH: u32 = 2560;
    const HEIGHT: u32 = 1440;

    /// One small triangle in the middle of the target (about 180 pixels),
    /// and two pixel programs that read one texel of a texture through a
    /// table, so that the view heap set is in use.
    const DRAW: &str = r#"
#define RS "DescriptorTable(SRV(t0))"
Texture2D<float4> image : register(t0);
[RootSignature(RS)]
float4 corner(uint i : SV_VertexID) : SV_Position {
    float2 p = float2((i << 1) & 2, i & 2);
    return float4(p * 0.02 - 0.01, 0.5, 1.0);
}
[RootSignature(RS)]
float4 first(float4 at : SV_Position) : SV_Target {
    return image.Load(int3(0, 0, 0));
}
[RootSignature(RS)]
float4 second(float4 at : SV_Position) : SV_Target {
    return 1.0 - image.Load(int3(0, 0, 0));
}
"#;

    /// A compute pass of next to nothing, as our clamp of an indirect
    /// record is: one group of one thread that writes one word.
    const WORK: &str = r#"
#define RS "UAV(u0)"
RWByteAddressBuffer words : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void work() {
    words.Store(0, words.Load(0) + 1);
}
"#;

    /// What changes between every two draws of a batch.
    #[derive(Clone, Copy, PartialEq)]
    enum Between {
        /// Nothing.
        Nothing,
        /// The pipeline: two alternate.
        Pipeline,
        /// A second texture goes from target to shader read and back.
        BarrierPair,
        /// The depth texture bound for testing goes from write to read or
        /// back.
        DepthMove,
        /// The pair of descriptor heaps: two pairs alternate.
        Heaps,
        /// The colour target: two alternate.
        Targets,
        /// A compute pass of ours of one group, and the pipeline back.
        Compute,
        /// The same between two waits for every earlier shader write, as
        /// the clamp records them.
        ComputeWithWaits,
    }

    struct Rig {
        queue: ID3D12CommandQueue,
        allocator: ID3D12CommandAllocator,
        list: ID3D12GraphicsCommandList,
        fence: ID3D12Fence,
        submitted: u64,
        event: HANDLE,
        root: ID3D12RootSignature,
        pipelines: [ID3D12PipelineState; 2],
        work_root: ID3D12RootSignature,
        work: ID3D12PipelineState,
        words: ID3D12Resource,
        other: ID3D12Resource,
        depth: ID3D12Resource,
        /// Kept alive: the views below name them.
        _kept: Vec<ID3D12Resource>,
        _target_heaps: [ID3D12DescriptorHeap; 2],
        heap_pairs: [[Option<ID3D12DescriptorHeap>; 2]; 2],
        tables: [D3D12_GPU_DESCRIPTOR_HANDLE; 2],
        targets: [D3D12_CPU_DESCRIPTOR_HANDLE; 2],
        depth_written: D3D12_CPU_DESCRIPTOR_HANDLE,
        depth_tested: D3D12_CPU_DESCRIPTOR_HANDLE,
        stamps: ID3D12QueryHeap,
        back: ID3D12Resource,
        card: String,
    }

    fn texture(
        device: &ID3D12Device,
        (width, height): (u32, u32),
        format: DXGI_FORMAT,
        flags: D3D12_RESOURCE_FLAGS,
        state: D3D12_RESOURCE_STATES,
    ) -> ID3D12Resource {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(width),
            Height: height,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: flags,
            ..Default::default()
        };
        let mut out: Option<ID3D12Resource> = None;
        // SAFETY: plain texture creation.
        unsafe {
            device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut out)
                .unwrap();
        }
        out.unwrap()
    }

    fn buffer(
        device: &ID3D12Device,
        size: u64,
        kind: D3D12_HEAP_TYPE,
        flags: D3D12_RESOURCE_FLAGS,
        state: D3D12_RESOURCE_STATES,
    ) -> ID3D12Resource {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: kind,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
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
        };
        let mut out: Option<ID3D12Resource> = None;
        // SAFETY: plain buffer creation.
        unsafe {
            device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut out)
                .unwrap();
        }
        out.unwrap()
    }

    fn heap(
        device: &ID3D12Device,
        kind: D3D12_DESCRIPTOR_HEAP_TYPE,
        count: u32,
        visible: bool,
    ) -> ID3D12DescriptorHeap {
        let flags = if visible {
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE
        } else {
            D3D12_DESCRIPTOR_HEAP_FLAG_NONE
        };
        // SAFETY: plain heap creation.
        unsafe {
            device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: count,
                    Flags: flags,
                    NodeMask: 0,
                })
                .unwrap()
        }
    }

    fn pipeline(
        device: &ID3D12Device,
        root: &ID3D12RootSignature,
        vs: &[u8],
        ps: &[u8],
    ) -> ID3D12PipelineState {
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        };
        let mut blend = D3D12_BLEND_DESC::default();
        blend.RenderTarget[0].RenderTargetWriteMask = 0xf;
        let mut formats = [DXGI_FORMAT(0); 8];
        formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        // SAFETY: the description points at live data and never releases
        // its pointer to the root signature.
        unsafe {
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(root),
                VS: code(vs),
                PS: code(ps),
                BlendState: blend,
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                // Depth is tested and never written, so the texture may be
                // in the write state or in the read state under one view.
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: true.into(),
                    DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ZERO,
                    DepthFunc: D3D12_COMPARISON_FUNC_LESS_EQUAL,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                RTVFormats: formats,
                DSVFormat: DXGI_FORMAT_D32_FLOAT,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            device.CreateGraphicsPipelineState(&desc).unwrap()
        }
    }

    impl Rig {
        /// The default adapter, as the layer takes it; `None` without one
        /// or on a software adapter.
        fn new() -> Option<Self> {
            let vs = compile(DRAW, s!("corner"), s!("vs_5_1")).ok()?;
            let ps = [
                compile(DRAW, s!("first"), s!("ps_5_1")).ok()?,
                compile(DRAW, s!("second"), s!("ps_5_1")).ok()?,
            ];
            let cs = compile(WORK, s!("work"), s!("cs_5_1")).ok()?;
            // SAFETY: plain object creation on a device of our own; the
            // views are made in heaps that live as long as the rig.
            unsafe {
                let mut device: Option<ID3D12Device> = None;
                crate::gate::card("indirect rig on the card");
                D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
                let device = device?;
                let desc = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
                    .and_then(|factory| {
                        factory.EnumAdapterByLuid::<IDXGIAdapter3>(device.GetAdapterLuid())
                    })
                    .ok()?
                    .cast::<IDXGIAdapter1>()
                    .ok()?
                    .GetDesc1()
                    .ok()?;
                if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 {
                    return None;
                }
                let card = String::from_utf16_lossy(&desc.Description)
                    .trim_end_matches('\0')
                    .to_owned();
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
                let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
                let event = CreateEventW(None, false, false, None).ok()?;

                let root: ID3D12RootSignature = device.CreateRootSignature(0, &vs[..]).ok()?;
                let pipelines = [
                    pipeline(&device, &root, &vs, &ps[0]),
                    pipeline(&device, &root, &vs, &ps[1]),
                ];
                let work_root: ID3D12RootSignature = device.CreateRootSignature(0, &cs[..]).ok()?;
                let work: ID3D12PipelineState = device
                    .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&work_root),
                        CS: D3D12_SHADER_BYTECODE {
                            pShaderBytecode: cs.as_ptr().cast(),
                            BytecodeLength: cs.len(),
                        },
                        ..Default::default()
                    })
                    .ok()?;

                let size = (WIDTH, HEIGHT);
                let colour = |state| {
                    texture(
                        &device,
                        size,
                        DXGI_FORMAT_R8G8B8A8_UNORM,
                        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                        state,
                    )
                };
                let target = [
                    colour(D3D12_RESOURCE_STATE_RENDER_TARGET),
                    colour(D3D12_RESOURCE_STATE_RENDER_TARGET),
                ];
                let other = colour(D3D12_RESOURCE_STATE_RENDER_TARGET);
                let depth = texture(
                    &device,
                    size,
                    DXGI_FORMAT_D32_FLOAT,
                    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
                    D3D12_RESOURCE_STATE_DEPTH_WRITE,
                );
                let image = texture(
                    &device,
                    (4, 4),
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    D3D12_RESOURCE_FLAG_NONE,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                );
                let words = buffer(
                    &device,
                    64 << 10,
                    D3D12_HEAP_TYPE_DEFAULT,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                );
                let back = buffer(
                    &device,
                    16,
                    D3D12_HEAP_TYPE_READBACK,
                    D3D12_RESOURCE_FLAG_NONE,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                );
                let mut stamps: Option<ID3D12QueryHeap> = None;
                device
                    .CreateQueryHeap(
                        &D3D12_QUERY_HEAP_DESC {
                            Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                            Count: 2,
                            NodeMask: 0,
                        },
                        &mut stamps,
                    )
                    .ok()?;
                let stamps = stamps?;

                // Target and depth views.
                let rtvs = heap(&device, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 2, false);
                let rtv_step = device
                    .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV)
                    as usize;
                let mut targets = [rtvs.GetCPUDescriptorHandleForHeapStart(); 2];
                targets[1].ptr += rtv_step;
                device.CreateRenderTargetView(&target[0], None, targets[0]);
                device.CreateRenderTargetView(&target[1], None, targets[1]);
                let dsvs = heap(&device, D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 2, false);
                let dsv_step = device
                    .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV)
                    as usize;
                let depth_written = dsvs.GetCPUDescriptorHandleForHeapStart();
                let mut depth_tested = depth_written;
                depth_tested.ptr += dsv_step;
                device.CreateDepthStencilView(&depth, None, depth_written);
                let tested = D3D12_DEPTH_STENCIL_VIEW_DESC {
                    Format: DXGI_FORMAT_D32_FLOAT,
                    ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
                    Flags: D3D12_DSV_FLAG_READ_ONLY_DEPTH,
                    ..Default::default()
                };
                device.CreateDepthStencilView(&depth, Some(&tested), depth_tested);

                // Two pairs of shader-visible heaps: views (one view of the
                // small texture each) and samplers (none used).
                let view_heaps = [
                    heap(&device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1, true),
                    heap(&device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1, true),
                ];
                let sampler_heaps = [
                    heap(&device, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, 1, true),
                    heap(&device, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, 1, true),
                ];
                for views in &view_heaps {
                    device.CreateShaderResourceView(
                        &image,
                        None,
                        views.GetCPUDescriptorHandleForHeapStart(),
                    );
                }
                let tables = [
                    view_heaps[0].GetGPUDescriptorHandleForHeapStart(),
                    view_heaps[1].GetGPUDescriptorHandleForHeapStart(),
                ];
                let heap_pairs = [
                    [Some(view_heaps[0].clone()), Some(sampler_heaps[0].clone())],
                    [Some(view_heaps[1].clone()), Some(sampler_heaps[1].clone())],
                ];

                // The first list: both targets and the depth texture cleared.
                list.ClearRenderTargetView(targets[0], &[0.0; 4], None);
                list.ClearRenderTargetView(targets[1], &[0.0; 4], None);
                list.ClearDepthStencilView(depth_written, D3D12_CLEAR_FLAG_DEPTH, 1.0, 0, None);
                let [first_target, second_target] = target;
                let mut rig = Rig {
                    queue,
                    allocator,
                    list,
                    fence,
                    submitted: 0,
                    event,
                    root,
                    pipelines,
                    work_root,
                    work,
                    words,
                    other,
                    depth,
                    _kept: vec![first_target, second_target, image],
                    _target_heaps: [rtvs, dsvs],
                    heap_pairs,
                    tables,
                    targets,
                    depth_written,
                    depth_tested,
                    stamps,
                    back,
                    card,
                };
                rig.finish();
                Some(rig)
            }
        }

        /// Closes the open list, runs it, waits for the card and opens the
        /// list again.
        fn finish(&mut self) {
            self.submitted += 1;
            // SAFETY: our list, queue and fence; the allocator is reset
            // only after the card finished everything recorded from it.
            unsafe {
                self.list.Close().unwrap();
                let run: ID3D12CommandList = self.list.cast().unwrap();
                self.queue.ExecuteCommandLists(&[Some(run)]);
                self.queue.Signal(&self.fence, self.submitted).unwrap();
                self.fence
                    .SetEventOnCompletion(self.submitted, self.event)
                    .unwrap();
                WaitForSingleObject(self.event, INFINITE);
                self.allocator.Reset().unwrap();
                self.list.Reset(&self.allocator, None).unwrap();
            }
        }

        /// What every list starts with: a new list has nothing set.
        fn begin(&self) {
            let l = &self.list;
            // SAFETY: an open list and live objects and views.
            unsafe {
                l.SetDescriptorHeaps(&self.heap_pairs[0]);
                l.SetGraphicsRootSignature(&self.root);
                l.SetPipelineState(&self.pipelines[0]);
                l.SetGraphicsRootDescriptorTable(0, self.tables[0]);
                l.OMSetRenderTargets(1, Some(&self.targets[0]), false, Some(&self.depth_tested));
                l.RSSetViewports(&[D3D12_VIEWPORT {
                    TopLeftX: 0.0,
                    TopLeftY: 0.0,
                    Width: WIDTH as f32,
                    Height: HEIGHT as f32,
                    MinDepth: 0.0,
                    MaxDepth: 1.0,
                }]);
                l.RSSetScissorRects(&[RECT {
                    left: 0,
                    top: 0,
                    right: WIDTH as i32,
                    bottom: HEIGHT as i32,
                }]);
                // A triangle list.
                l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(4));
            }
        }

        /// One batch of [`DRAWS`] draws in `lists` lists run one by one,
        /// with `between` recorded before every draw: the microseconds a
        /// draw took on the card, and the milliseconds recording took.
        fn batch(&mut self, between: Between, lists: u32) -> (f64, f64) {
            let (target, read, written, tested) = (
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_DEPTH_WRITE,
                D3D12_RESOURCE_STATE_DEPTH_READ,
            );
            let started = std::time::Instant::now();
            let mut drawn = 0u32;
            for part in 0..lists {
                let l = &self.list;
                // SAFETY: an open list; our query heap; live objects.
                unsafe {
                    if part == 0 {
                        l.EndQuery(&self.stamps, D3D12_QUERY_TYPE_TIMESTAMP, 0);
                    }
                }
                self.begin();
                // SAFETY: an open list with everything set; live objects.
                // Every state moved is moved back within the batch (the
                // draws of a list are an even number).
                unsafe {
                    for _ in 0..DRAWS / lists {
                        let odd = (drawn % 2) as usize;
                        match between {
                            Between::Nothing => {}
                            Between::Pipeline => l.SetPipelineState(&self.pipelines[odd]),
                            Between::BarrierPair => {
                                l.ResourceBarrier(&[transition(&self.other, target, read)]);
                                l.ResourceBarrier(&[transition(&self.other, read, target)]);
                            }
                            Between::DepthMove => {
                                let (from, to) = if odd == 0 {
                                    (written, tested)
                                } else {
                                    (tested, written)
                                };
                                l.ResourceBarrier(&[transition(&self.depth, from, to)]);
                            }
                            Between::Heaps => {
                                l.SetDescriptorHeaps(&self.heap_pairs[odd]);
                                l.SetGraphicsRootDescriptorTable(0, self.tables[odd]);
                            }
                            Between::Targets => {
                                l.OMSetRenderTargets(
                                    1,
                                    Some(&self.targets[odd]),
                                    false,
                                    Some(&self.depth_tested),
                                );
                            }
                            Between::Compute | Between::ComputeWithWaits => {
                                let waits = between == Between::ComputeWithWaits;
                                if waits {
                                    l.ResourceBarrier(&[super::uav_barrier()]);
                                }
                                l.SetComputeRootSignature(&self.work_root);
                                l.SetPipelineState(&self.work);
                                l.SetComputeRootUnorderedAccessView(
                                    0,
                                    self.words.GetGPUVirtualAddress(),
                                );
                                l.Dispatch(1, 1, 1);
                                if waits {
                                    l.ResourceBarrier(&[super::uav_barrier()]);
                                }
                                l.SetPipelineState(&self.pipelines[0]);
                            }
                        }
                        l.DrawInstanced(3, 1, 0, 0);
                        drawn += 1;
                    }
                    if part + 1 < lists {
                        // The next list of the batch: this one is sent on
                        // its own and the list is opened again at once
                        // (the allocator is not reset before the card is
                        // done with all of them).
                        l.Close().unwrap();
                        let run: ID3D12CommandList = l.cast().unwrap();
                        self.queue.ExecuteCommandLists(&[Some(run)]);
                        l.Reset(&self.allocator, None).unwrap();
                    } else {
                        l.EndQuery(&self.stamps, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                        l.ResolveQueryData(
                            &self.stamps,
                            D3D12_QUERY_TYPE_TIMESTAMP,
                            0,
                            2,
                            &self.back,
                            0,
                        );
                    }
                }
            }
            let recording = started.elapsed().as_secs_f64() * 1e3;
            self.finish();
            let mut data = std::ptr::null_mut();
            let range = D3D12_RANGE { Begin: 0, End: 16 };
            // SAFETY: a read-back buffer the finished list resolved two
            // timestamps into.
            let ticks = unsafe {
                self.back.Map(0, Some(&range), Some(&mut data)).unwrap();
                let stamps = std::slice::from_raw_parts(data.cast::<u64>(), 2).to_vec();
                self.back.Unmap(0, None);
                stamps[1].saturating_sub(stamps[0])
            };
            // SAFETY: a plain query of our queue.
            let frequency = unsafe { self.queue.GetTimestampFrequency() }
                .unwrap_or(1)
                .max(1);
            (
                ticks as f64 * 1e6 / frequency as f64 / f64::from(drawn.max(1)),
                recording,
            )
        }
    }

    #[test]
    #[ignore = "a measurement on the card: run it by name with --ignored --nocapture"]
    fn gpu_bare_command_cost() {
        let Some(mut rig) = Rig::new() else {
            eprintln!("no hardware adapter, or our shaders did not compile; skipped");
            return;
        };
        eprintln!(
            "bare command cost on {}: {DRAWS} one-triangle draws into {WIDTH}x{HEIGHT}, three batches each",
            rig.card
        );
        // The first batch pays for whatever the driver does at first use.
        rig.batch(Between::Nothing, 1);
        let variants = [
            ("(a) nothing changes between draws", Between::Nothing, 1),
            ("(b) another pipeline every draw", Between::Pipeline, 1),
            (
                "(c) a barrier pair on a second texture every draw",
                Between::BarrierPair,
                1,
            ),
            (
                "(d) the tested depth texture moved between write and read every draw",
                Between::DepthMove,
                1,
            ),
            (
                "(e) another pair of descriptor heaps every draw",
                Between::Heaps,
                1,
            ),
            ("(f) another colour target every draw", Between::Targets, 1),
            (
                "(g) nothing changes, in 100 lists run one by one",
                Between::Nothing,
                100,
            ),
            (
                "(h) a compute pass of ours of one group before every draw",
                Between::Compute,
                1,
            ),
            (
                "(i) the same pass between two waits for earlier shader writes",
                Between::ComputeWithWaits,
                1,
            ),
        ];
        let mut least = Vec::new();
        for (name, between, lists) in variants {
            let mut runs: Vec<(f64, f64)> = (0..3).map(|_| rig.batch(between, lists)).collect();
            runs.sort_by(|a, b| a.0.total_cmp(&b.0));
            eprintln!(
                "{name}: {:.2} microseconds a draw on the card (the three: {:.2}, {:.2}, {:.2}); recording took {:.1} ms",
                runs[0].0, runs[0].0, runs[1].0, runs[2].0, runs[0].1
            );
            least.push(runs[0].0);
        }
        assert!(
            least.iter().all(|us| us.is_finite() && *us > 0.0),
            "the card gave no time for a batch"
        );
    }
}
