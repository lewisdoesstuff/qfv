//! `VICTORY_CLAMP_RING` (on by default since base30; `=0` off; `VICTORY_AB`
//! can flip it): each
//! inline indirect clamp of a recording writes its own stretch of the
//! list's scratch buffer, one after the other, and an enhanced buffer
//! barrier makes it readable as indirect arguments.
//!
//! Why: in mission1 (trace 496/502, frame 3300) the barrier before each
//! inline clamp cost 19.3 us, 979 a frame, 15.15 of the 17.4 ms of barriers.
//! Every clamp wrote the scratch buffer at offset 0, so the buffer went from
//! INDIRECT_ARGUMENT back to UNORDERED_ACCESS before each clamp: the card
//! waited for the last execution to have read it and flushed. Here no
//! stretch is written twice in a recording (the buffer grows instead), so
//! the clamp needs only the wait for the title's earlier shader writes (a
//! global UAV barrier, as the title's own waits: 1.3 us), and after it one
//! buffer barrier from compute writes to indirect reads, with no state
//! change: buffers have no layout under enhanced barriers. The scratch
//! buffer is never moved by a legacy transition while the ring has it
//! (buffers are promoted from common and decay to it between submissions).
//!
//! Chosen once per recording, so a list never mixes the two ways; and only
//! where the device has enhanced barriers.

use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use crate::host::HostList;

/// A recording's ring: whether it uses one (chosen at its first clamp), the
/// scratch buffer it writes (by interface pointer) and the next free byte.
#[derive(Default)]
pub(crate) struct Ring {
    on: Option<bool>,
    buffer: usize,
    cursor: u64,
}

/// Tests: the ring on whatever the variable says.
#[cfg(test)]
pub(crate) static FORCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Stretches start 256 bytes apart (more than any record's alignment).
const ALIGN: u64 = 256;

fn supported() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let Some(host) = crate::host::host() else {
            return false;
        };
        let mut o12 = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
        // SAFETY: a plain query that fills our structure.
        let ok = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS12,
                (&raw mut o12).cast(),
                size_of_val(&o12) as u32,
            )
        }
        .is_ok()
            && o12.EnhancedBarriersSupported.as_bool();
        tracing::info!(
            supported = ok,
            "enhanced barriers (VICTORY_CLAMP_RING uses them for the indirect clamps' scratch buffer)"
        );
        ok
    })
}

/// Whether this recording of `list` clamps into a ring: chosen at its first
/// clamp and kept to its end.
pub(crate) fn active(list: &HostList) -> bool {
    if let Some(on) = list.with_ring(|r| r.on) {
        return on;
    }
    // Tests take the ring only when they ask for it ([`FORCE`]): the
    // others check the clamp at offset 0.
    #[cfg(test)]
    let wanted = FORCE.load(std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(test))]
    let wanted = crate::toggled!("VICTORY_CLAMP_RING", on);
    let on = wanted && supported() && list.list.cast::<ID3D12GraphicsCommandList7>().is_ok();
    list.with_ring(|r| r.on = Some(on));
    on
}

/// The scratch buffer and the offset in it for a clamp of `bytes`.
pub(crate) fn place(list: &HostList, bytes: u64) -> Option<(ID3D12Resource, u64)> {
    let step = bytes.next_multiple_of(ALIGN);
    let (buffer, cursor) = list.with_ring(|r| (r.buffer, r.cursor));
    let dst = list.indirect_scratch(cursor + step)?;
    let raw = dst.as_raw() as usize;
    // A bigger buffer replaced the last one (kept alive to the list's
    // reset): its stretches start over.
    let at = if raw == buffer { cursor } else { 0 };
    list.with_ring(|r| {
        r.buffer = raw;
        r.cursor = at + step;
    });
    Some((dst, at))
}

/// After a clamp into `dst`: its compute writes are
/// readable as indirect arguments. False if the list has no enhanced
/// barriers (then nothing is recorded).
pub(crate) fn readable(l: &ID3D12GraphicsCommandList, dst: &ID3D12Resource) -> bool {
    let Ok(l7) = l.cast::<ID3D12GraphicsCommandList7>() else {
        return false;
    };
    let barrier = D3D12_BUFFER_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        SyncAfter: D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
        AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        AccessAfter: D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
        pResource: std::mem::ManuallyDrop::new(Some(dst.clone())),
        // The runtime takes whole buffers only (Offset 0, Size UINT64_MAX).
        // That orders this clamp's writes before every later indirect read
        // of the buffer: no state changes, so nothing waits that need not.
        Offset: 0,
        Size: u64::MAX,
    };
    let group = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_BUFFER,
        NumBarriers: 1,
        Anonymous: D3D12_BARRIER_GROUP_0 {
            pBufferBarriers: &raw const barrier,
        },
    };
    // SAFETY: an open list; the barrier names a live buffer of the list's.
    unsafe { l7.Barrier(&[group]) };
    drop(std::mem::ManuallyDrop::into_inner(barrier.pResource));
    true
}
