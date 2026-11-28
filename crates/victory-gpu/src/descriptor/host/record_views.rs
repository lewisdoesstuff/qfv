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

/// Since the last line: entries put in the map by the sync's thread and
/// elsewhere (the catch-up on victory-submit, or a draw), and records of
/// ours the sync made no entry for (none free).
static PUT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// An entry went into the map (or `refused`: its group was full).
pub(crate) fn note_put(refused: bool) {
    if refused {
        return;
    }
    let sync = SYNC_THREAD.with(std::cell::Cell::get);
    PUT[usize::from(!sync)].fetch_add(1, Relaxed);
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

/// With the frame line: the map's counts per frame and, verifying, the
/// card's counters since the last line.
pub(crate) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    use super::record_map::COUNTS;
    let [inserted, removed, refused, reused] = [0, 1, 2, 3].map(|i| COUNTS[i].swap(0, Relaxed));
    let [sync, elsewhere, _] = [0, 1, 2].map(|i| PUT[i].swap(0, Relaxed));
    tracing::info!(
        "record map per frame (VICTORY_RECORD_VIEWS=1): {:.0} entries put in ({:.0} by the sync's thread, {:.0} \
         elsewhere: the catch-up on victory-submit), {:.0} let go of, {:.1} refused (their group full: SLOT_VIEW's way), \
         {:.1} into a tomb",
        inserted as f64 / frames,
        sync as f64 / frames,
        elsewhere as f64 / frames,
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
