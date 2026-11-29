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

/// The verify counters (`SLOT_RECORD_VERIFY`): a buffer the card adds to
/// and the host reads, and its GPU address.
struct Counters {
    _buffer: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    data: usize,
    gpu: u64,
}

// SAFETY: D3D12 objects are free-threaded; the mapping is only read.
unsafe impl Send for Counters {}
unsafe impl Sync for Counters {}

fn counters() -> Option<&'static Counters> {
    static C: std::sync::OnceLock<Option<Counters>> = std::sync::OnceLock::new();
    C.get_or_init(|| {
        let dwords = u64::from(victory_shader::emit::RECORD_VERIFY_DWORDS);
        let (buffer, data) = crate::host::host()?.shared_buffer(dwords * 4)?;
        crate::host::name(&buffer, || "record map verify counters".to_owned());
        // SAFETY: a fresh mapping of that many bytes; a live buffer.
        let gpu = unsafe {
            std::ptr::write_bytes(data, 0, (dwords * 4) as usize);
            buffer.GetGPUVirtualAddress()
        };
        Some(Counters {
            _buffer: buffer,
            data: data as usize,
            gpu,
        })
    })
    .as_ref()
}

/// The verify counters' GPU address (root UAV `u<SLOT_RECORD_VERIFY>`).
pub(crate) fn verify_gpu() -> Option<u64> {
    counters().map(|c| c.gpu)
}

/// The verify counters' dword `k` (the card may be adding to it).
pub(crate) fn verify_word(k: u32) -> Option<u32> {
    if k >= victory_shader::emit::RECORD_VERIFY_DWORDS {
        return None;
    }
    let c = counters()?;
    // SAFETY: inside the counters' mapping (`k` below its dwords).
    Some(unsafe { (c.data as *const u32).add(k as usize).read_volatile() })
}

/// Sets the verify counters' dword `k` (the marks the card reads,
/// `victory_shader::emit::RECORD_BUFFERS_MARKS_AT`).
pub(crate) fn verify_store(k: u32, v: u32) {
    if k >= victory_shader::emit::RECORD_VERIFY_DWORDS {
        return;
    }
    if let Some(c) = counters() {
        // SAFETY: inside the counters' mapping (`k` below its dwords).
        unsafe { (c.data as *mut u32).add(k as usize).write_volatile(v) };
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
