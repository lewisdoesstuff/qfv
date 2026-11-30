//! `VICTORY_RECORD_VIEWS=1` with `VICTORY_SLOT_VIEW=1` (R2 option (d), D1;
//! cpath/R2-OPTION-D.md; the translator's half is
//! `victory_shader::emit::lower::record_views`): the card finds a view by
//! its record in the record map (`record_map`), which the host keeps:
//!
//! - **making:** the heap sync makes each new entry for draws when it
//!   names it (not left to a draw), writes the key the entry was made for
//!   (verify's table), then puts the entry in the map. The sync's thread
//!   does most of it; what the catch-up on victory-submit still makes is
//!   counted apart ([`line`]);
//! - **letting go:** an entry leaves the map when its grave is done, before
//!   it is free for another record;
//! - **draws:** a table at its title slots only makes its views readable;
//!   no entry is found or made for it;
//! - **records on the card:** the view heap's title memory is pushed at each
//!   submission's start (`crate::c4push`, `VICTORY_R1_PUSH=1` with
//!   `VICTORY_C4_TABLE=1 VICTORY_C4_READ=1`); without it the card reads the
//!   stand-in of zeros, so every read takes SLOT_VIEW's way.
//!
//! `VICTORY_RECORD_VIEWS_VERIFY=1`: shaders use SLOT_VIEW's index and count
//! what the map would have given in [`verify_gpu`]'s buffer, logged a frame.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::super::VIEW_TAG;

/// Whether the card finds views through the record map (with entries).
pub(crate) fn on() -> bool {
    super::entries::on() && victory_shader::emit::record_views_on()
}

/// `VICTORY_D1_LITE` (toggled!, live, off; with `VICTORY_SLOT_VIEW=1`):
/// D1's host half alone. Shaders are SLOT_VIEW's (no translation changes):
/// the card reads SLOT_VIEW's table at execution, after the submission's
/// catch-up, so with the sync making every entry (and the table's dword)
/// before then, a table at its title slots needs nothing of its draws but
/// readable. What the record map would add is safety against the title
/// rewriting a slot a running submission reads, which the console's
/// contract rules out.
pub(crate) fn lite() -> bool {
    super::entries::on() && crate::toggled!("VICTORY_D1_LITE")
}

/// Whether the heap sync makes every entry for draws (D1 or D1-lite).
pub(crate) fn sync_makes() -> bool {
    on() || lite()
}

/// `VICTORY_D1_LITE_VERIFY` (toggled!, off; diagnostics): at each
/// submission, after its catch-up, every title slot its lists' tables read
/// is checked: does SLOT_VIEW's table name an entry made from the record
/// there now, made for draws? Reads are noted one frame in 16.
pub(crate) fn lite_verify() -> bool {
    lite() && crate::toggled!("VICTORY_D1_LITE_VERIFY")
}

/// Whether the map is only verified.
pub(crate) fn verify() -> bool {
    on() && victory_shader::emit::record_views_verify()
}

/// The map key of a record: its dwords 1-2 if it is a view of ours (the
/// rest of the record is not read by the card).
pub(crate) fn key_of(record: &[u8]) -> Option<(u32, u32)> {
    let w = |at: usize| -> Option<u32> {
        Some(u32::from_le_bytes(record.get(at..at + 4)?.try_into().ok()?))
    };
    let (tag, i, g) = (w(0)?, w(4)?, w(8)?);
    (tag == VIEW_TAG && g != 0 && g != victory_shader::emit::RECORD_MAP_TOMB).then_some((i, g))
}

thread_local! {
    /// This thread is the heap sync's own.
    static SYNC_THREAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// At the heap sync thread's start.
pub(crate) fn note_sync_thread() {
    SYNC_THREAD.with(|s| s.set(true));
}

/// Since the last line: entries made for draws by the sync's thread, and
/// elsewhere (the catch-up on victory-submit).
static PUT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The sync made an entry for draws.
pub(crate) fn note_made() {
    let sync = SYNC_THREAD.with(std::cell::Cell::get);
    PUT[usize::from(!sync)].fetch_add(1, Relaxed);
}

/// `VICTORY_D1_LITE_VERIFY`: per host list, the title slots (record
/// handles) its tables read.
static READS: std::sync::Mutex<Vec<(usize, Vec<u64>)>> = std::sync::Mutex::new(Vec::new());

/// Since the last line: slots checked, wrong (SLOT_VIEW's entry made from
/// another record), unmade (the right entry, not made for draws).
static CHECKED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// A draw of `list` reads the title slot at `handle` through a table.
pub(crate) fn note_read(list: &crate::host::HostList, handle: u64) {
    // One frame in 16 (a lock a read: what it costs falls in D1-lite's
    // phase of an A/B, spread over the phase's frames).
    if !lite_verify() || !crate::frame::current().is_multiple_of(16) {
        return;
    }
    let at = std::ptr::from_ref(list) as usize;
    let mut reads = READS.lock().unwrap_or_else(|e| e.into_inner());
    // Lists recorded and never submitted: let go of.
    if reads.len() > 4096 {
        reads.clear();
    }
    match reads.iter_mut().find(|(l, _)| *l == at) {
        Some((_, v)) => {
            if v.len() < 1 << 18 {
                v.push(handle);
            }
        }
        None => reads.push((at, vec![handle])),
    }
}

/// At a submission, after its catch-up: the slots `runs` read, checked.
pub(crate) fn verify_submission(runs: &[&crate::host::HostList]) {
    if !lite_verify() {
        return;
    }
    let mut taken = Vec::new();
    {
        let mut reads = READS.lock().unwrap_or_else(|e| e.into_inner());
        for l in runs {
            let at = std::ptr::from_ref(*l) as usize;
            if let Some(k) = reads.iter().position(|(r, _)| *r == at) {
                taken.push(reads.swap_remove(k).1);
            }
        }
    }
    let (mut checked, mut wrong, mut unmade) = (0u64, 0u64, 0u64);
    for handle in taken.into_iter().flatten() {
        let Some((heap, index)) = crate::descriptor::shader_slot(handle) else {
            continue;
        };
        let Some(host) = heap.host() else {
            continue;
        };
        if let Some((same, ready)) = host.entry_shows(index, handle) {
            checked += 1;
            wrong += u64::from(!same);
            unmade += u64::from(same && !ready);
        }
    }
    for (k, v) in [checked, wrong, unmade].into_iter().enumerate() {
        CHECKED[k].fetch_add(v, Relaxed);
    }
}

/// The verify counters (`SLOT_RECORD_VERIFY`): a buffer in the card's
/// memory the shaders add to, and a copy of it the host reads, brought up
/// to date ahead of each submission by a list recorded once (main, after
/// run 833: shaders' atomics on system memory were the suspect of the
/// hangs, and stage 2a's verify adds from every read through a window).
struct Counters {
    _buffer: ID3D12Resource,
    _back: ID3D12Resource,
    _allocator: ID3D12CommandAllocator,
    copy: Vec<ID3D12CommandList>,
    next: std::sync::atomic::AtomicUsize,
    /// The copy's mapping.
    data: usize,
    gpu: u64,
}

/// The copy lists' ring.
const COPIES: usize = 8;

// SAFETY: D3D12 objects are free-threaded; the mapping is only read.
unsafe impl Send for Counters {}
unsafe impl Sync for Counters {}

use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12CommandAllocator,
    ID3D12CommandList, ID3D12CommandQueue, ID3D12GraphicsCommandList, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

fn counters() -> Option<&'static Counters> {
    static C: std::sync::OnceLock<Option<Counters>> = std::sync::OnceLock::new();
    C.get_or_init(|| {
        let bytes = u64::from(victory_shader::emit::RECORD_VERIFY_DWORDS) * 4;
        let host = crate::host::host()?;
        // Zeros at first (a committed buffer is made zeroed).
        let buffer = host.uav_buffer(bytes)?;
        crate::host::name(&buffer, || "record verify counters (card)".to_owned());
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut back: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of a readback buffer, and a
        // list of ours recorded once: the copy of the counters into it.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut back,
                )
                .ok()?;
            let back = back?;
            back.Map(0, None, Some(&mut data)).ok()?;
            std::ptr::write_bytes(data.cast::<u8>(), 0, bytes as usize);
            crate::host::name(&back, || "record verify counters (copy)".to_owned());
            let allocator: ID3D12CommandAllocator = host
                .device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .ok()?;
            // A ring of the same list (one is never sent again while it may
            // still run: submissions in flight are few).
            let mut copy = Vec::with_capacity(COPIES);
            for _ in 0..COPIES {
                let list: ID3D12GraphicsCommandList = host
                    .device
                    .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                    .ok()?;
                list.CopyBufferRegion(&back, 0, &buffer, 0, bytes);
                list.Close().ok()?;
                copy.push(windows::core::Interface::cast(&list).ok()?);
            }
            let gpu = buffer.GetGPUVirtualAddress();
            Some(Counters {
                _buffer: buffer,
                _back: back,
                _allocator: allocator,
                copy,
                next: std::sync::atomic::AtomicUsize::new(0),
                data: data as usize,
                gpu,
            })
        }
    })
    .as_ref()
}

/// Ahead of a submission (`crate::c4table::flush`): the counters' copy
/// brought up to date with the submissions before it, once there are
/// counters (a shader that adds to them was bound).
pub(crate) fn verify_copy(queue: &ID3D12CommandQueue) {
    if !COPYING.load(Relaxed) {
        return;
    }
    if let Some(c) = counters() {
        // SAFETY: a closed list of ours, its buffers alive for the process;
        // the queue runs it in order with the submissions around it.
        let at = c.next.fetch_add(1, Relaxed) % COPIES;
        unsafe { queue.ExecuteCommandLists(&[Some(c.copy[at].clone())]) };
    }
}

/// The verify counters' GPU address (root UAV `u<SLOT_RECORD_VERIFY>`).
pub(crate) fn verify_gpu() -> Option<u64> {
    let gpu = counters().map(|c| c.gpu);
    if gpu.is_some() {
        COPYING.store(true, Relaxed);
    }
    gpu
}

/// Whether a shader was given the counters (so they are copied).
static COPYING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The verify counters' dword `k` as of the last copy.
pub(crate) fn verify_word(k: u32) -> Option<u32> {
    if k >= victory_shader::emit::RECORD_VERIFY_DWORDS {
        return None;
    }
    let c = counters()?;
    // SAFETY: inside the copy's mapping (`k` below its dwords).
    Some(unsafe { (c.data as *const u32).add(k as usize).read_volatile() })
}

/// The marks (`SLOT_RECORD_MARKS`): a buffer in system memory the host
/// writes and shaders read.
struct Marks {
    _buffer: ID3D12Resource,
    data: usize,
    gpu: u64,
}

// SAFETY: D3D12 objects are free-threaded; the mapping is written with
// volatile stores of whole dwords.
unsafe impl Send for Marks {}
unsafe impl Sync for Marks {}

fn marks() -> Option<&'static Marks> {
    static M: std::sync::OnceLock<Option<Marks>> = std::sync::OnceLock::new();
    M.get_or_init(|| {
        let bytes = u64::from(victory_shader::emit::RECORD_MARKS_DWORDS) * 4;
        let (buffer, data) = crate::host::host()?.shared_buffer(bytes)?;
        crate::host::name(&buffer, || "record verify marks".to_owned());
        // SAFETY: a fresh mapping of that many bytes; a live buffer.
        let gpu = unsafe {
            std::ptr::write_bytes(data, 0, bytes as usize);
            buffer.GetGPUVirtualAddress()
        };
        Some(Marks {
            _buffer: buffer,
            data: data as usize,
            gpu,
        })
    })
    .as_ref()
}

/// The marks' GPU address (root UAV `u<SLOT_RECORD_MARKS>`).
pub(crate) fn marks_gpu() -> Option<u64> {
    marks().map(|m| m.gpu)
}

/// Sets title slot `index`'s mark.
pub(crate) fn mark_store(index: u32, v: u32) {
    if index >= victory_shader::emit::RECORD_MARKS_DWORDS {
        return;
    }
    if let Some(m) = marks() {
        // SAFETY: inside the marks' mapping (`index` below its dwords).
        unsafe { (m.data as *mut u32).add(index as usize).write_volatile(v) };
    }
}

/// With the frame line: the map's counts per frame and, verifying, the
/// card's counters since the last line.
pub(crate) fn line(frames: f64) {
    if frames <= 0.0 {
        return;
    }
    let [sync, elsewhere, _] = [0, 1, 2].map(|i| PUT[i].swap(0, Relaxed));
    let [checked, wrong, unmade] = [0, 1, 2].map(|i| CHECKED[i].swap(0, Relaxed));
    if sync + elsewhere > 0 || sync_makes() {
        tracing::info!(
            "entries made for draws by the heap sync per frame (VICTORY_D1_LITE={}, VICTORY_RECORD_VIEWS={}): {:.0} by \
             the sync's thread, {:.0} elsewhere (the catch-up on victory-submit)",
            u8::from(lite()),
            u8::from(on()),
            sync as f64 / frames,
            elsewhere as f64 / frames,
        );
    }
    if checked > 0 {
        if wrong > 0 {
            tracing::error!(
                wrong,
                "VICTORY_D1_LITE_VERIFY: a table's title slot names an entry made from another record at its submission"
            );
        }
        tracing::info!(
            "D1-lite verify per frame (VICTORY_D1_LITE_VERIFY=1, reads noted 1 frame in 16): {:.0} tables' title slots checked at their \
             submission, {:.1} wrong (SLOT_VIEW's entry made from another record), {:.1} right but not made for draws",
            checked as f64 / frames,
            wrong as f64 / frames,
            unmade as f64 / frames,
        );
    }
    if !on() {
        return;
    }
    use super::record_map::COUNTS;
    let [inserted, removed, refused, reused] = [0, 1, 2, 3].map(|i| COUNTS[i].swap(0, Relaxed));
    tracing::info!(
        "record map per frame (VICTORY_RECORD_VIEWS=1): {:.0} entries put in, {:.0} let go of, {:.1} refused (their \
         group full: SLOT_VIEW's way), {:.1} into a tomb",
        inserted as f64 / frames,
        removed as f64 / frames,
        refused as f64 / frames,
        reused as f64 / frames,
    );
    if !verify() {
        return;
    }
    let Some(c) = counters() else {
        return;
    };
    static LAST: std::sync::Mutex<[u32; 5]> = std::sync::Mutex::new([0; 5]);
    // SAFETY: inside the counters' mapping; the card may be adding.
    let now: [u32; 5] =
        std::array::from_fn(|k| unsafe { (c.data as *const u32).add(k).read_volatile() });
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let d: [u32; 5] = std::array::from_fn(|k| now[k].wrapping_sub(last[k]));
    *last = now;
    // By class (`lower/record_views.rs`): found right, wrong, right where
    // SLOT_VIEW's was stale, a record of ours missed, not ours.
    let [right, wrong, stale, missed, other] = d.map(|v| f64::from(v) / frames);
    let reads = right + wrong + stale + missed + other;
    let hits = right + wrong + stale;
    if d[1] > 0 {
        tracing::error!(
            wrong,
            "VICTORY_RECORD_VIEWS_VERIFY: the record map named an entry made for another record"
        );
    }
    tracing::info!(
        "record map verify per frame (VICTORY_RECORD_VIEWS_VERIFY=1): {reads:.0} title-slot reads, {hits:.0} found in \
         the map, {wrong:.1} wrong (an entry made for another record), {stale:.0} where SLOT_VIEW's table was stale \
         (the map right), {missed:.0} records of ours the map missed"
    );
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_records_key_is_its_view_words_if_ours() {
        let mut r = [0u8; 32];
        r[..4].copy_from_slice(&super::VIEW_TAG.to_le_bytes());
        r[4..8].copy_from_slice(&7u32.to_le_bytes());
        r[8..12].copy_from_slice(&3u32.to_le_bytes());
        r[20] = 9;
        assert_eq!(super::key_of(&r), Some((7, 3)));
        assert_eq!(super::VIEW_TAG, victory_shader::emit::RECORD_VIEW_TAG);
        r[0] = 0;
        assert_eq!(super::key_of(&r), None);
    }
}
