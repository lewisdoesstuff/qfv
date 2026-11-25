//! Diagnostics: the card's time in our own lists of each submission,
//! measured with timestamps in the lists themselves, as the title's
//! submissions run (sent ahead, the relay on), unlike `VICTORY_GPU_TIMING`,
//! which waits for every list on its own and turns sending ahead off.
//!
//! On with the frame budget (`VICTORY_FRAME_BUDGET`) unless
//! `VICTORY_CARD_TIME=0`. A pair of timestamps opens and closes each of our
//! lists ([`Kind`]); timestamps are written when the work before them is
//! done, so a pair is the card's time from the end of what ran before the
//! list to the end of the list. The pairs are read back lazily (a slot is
//! done once both its words are no longer zero) at the report, which says
//! the milliseconds a frame by kind beside the frame budget's "card busy".

use std::collections::VecDeque;
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;

/// Which of our lists a pair times.
#[derive(Clone, Copy)]
pub(crate) enum Kind {
    /// `card_before`: title bytes sent up to copies in the card's memory,
    /// and the hash passes over them, ahead of the submission's lists.
    Sends = 0,
    /// The compare after the submission's lists (and the in-flight fetch,
    /// when on).
    Compare = 1,
    /// A title list's state prelude: texture transitions, depth twins.
    Prelude = 2,
}

const KINDS: usize = 3;
const NAMES: [&str; KINDS] = [
    "sends and hash passes ahead of the lists (card_before)",
    "compares after the lists",
    "state preludes (transitions, depth twins)",
];

/// Timestamp pairs in the ring.
const PAIRS: usize = 4096;

struct Stamps {
    heap: ID3D12QueryHeap,
    back: ID3D12Resource,
    words: *mut u64,
    frequency: u64,
    next: usize,
    /// Pairs written into lists and not yet read: (pair, kind).
    pending: VecDeque<(usize, Kind)>,
    /// Ticks and pairs by kind since the last report; pairs lost (the ring
    /// came round before they were read).
    ticks: [u64; KINDS],
    count: [u64; KINDS],
    lost: u64,
}

// SAFETY: free-threaded D3D12 objects and a mapping of a read-back buffer,
// behind the lock.
unsafe impl Send for Stamps {}

static STAMPS: Mutex<Option<Stamps>> = Mutex::new(None);

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        crate::budget::on() && std::env::var_os("VICTORY_CARD_TIME").is_none_or(|v| v != "0")
    })
}

fn make() -> Option<Stamps> {
    let host = crate::host::host()?;
    let mut heap: Option<ID3D12QueryHeap> = None;
    // SAFETY: plain object creation and a mapping of a read-back buffer.
    unsafe {
        host.device
            .CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC {
                    Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                    Count: (PAIRS * 2) as u32,
                    NodeMask: 0,
                },
                &mut heap,
            )
            .ok()?;
        let back = host.read_back_buffer((PAIRS * 2 * 8) as u64)?;
        let mut words = std::ptr::null_mut();
        back.Map(0, None, Some(&mut words)).ok()?;
        let words = words.cast::<u64>();
        std::ptr::write_bytes(words, 0, PAIRS * 2);
        Some(Stamps {
            heap: heap?,
            back,
            words,
            frequency: host.queue().GetTimestampFrequency().ok()?.max(1),
            next: 0,
            pending: VecDeque::new(),
            ticks: [0; KINDS],
            count: [0; KINDS],
            lost: 0,
        })
    }
}

/// Opens a pair in `list` (being recorded): its first timestamp. Pass what
/// it returns to [`end`] before the list is closed.
pub(crate) fn begin(list: &ID3D12GraphicsCommandList, kind: Kind) -> Option<(usize, Kind)> {
    if !on() {
        return None;
    }
    let mut s = STAMPS.lock().unwrap_or_else(|e| e.into_inner());
    if s.is_none() {
        *s = make();
    }
    let s = s.as_mut()?;
    let pair = s.next;
    s.next = (s.next + 1) % PAIRS;
    if let Some(i) = s.pending.iter().position(|&(p, _)| p == pair) {
        s.pending.remove(i);
        s.lost += 1;
    }
    // SAFETY: inside the mapping; the card is done with this pair (or it
    // was counted lost above).
    unsafe {
        std::ptr::write_volatile(s.words.add(pair * 2), 0);
        std::ptr::write_volatile(s.words.add(pair * 2 + 1), 0);
        list.EndQuery(&s.heap, D3D12_QUERY_TYPE_TIMESTAMP, (pair * 2) as u32);
    }
    Some((pair, kind))
}

/// Closes a pair [`begin`] opened in `list`.
pub(crate) fn end(list: &ID3D12GraphicsCommandList, opened: Option<(usize, Kind)>) {
    let Some((pair, kind)) = opened else {
        return;
    };
    let mut s = STAMPS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = s.as_mut() else {
        return;
    };
    // SAFETY: the pair's queries; the read-back buffer stays in the copy
    // destination state.
    unsafe {
        list.EndQuery(&s.heap, D3D12_QUERY_TYPE_TIMESTAMP, (pair * 2 + 1) as u32);
        list.ResolveQueryData(
            &s.heap,
            D3D12_QUERY_TYPE_TIMESTAMP,
            (pair * 2) as u32,
            2,
            &s.back,
            (pair * 2 * 8) as u64,
        );
    }
    s.pending.push_back((pair, kind));
}

/// Reads the pairs the card has written.
fn take(s: &mut Stamps) {
    let words = s.words;
    let mut left = VecDeque::new();
    for (pair, kind) in s.pending.drain(..) {
        // SAFETY: inside the mapping; the card writes whole words.
        let (a, b) = unsafe {
            (
                std::ptr::read_volatile(words.add(pair * 2)),
                std::ptr::read_volatile(words.add(pair * 2 + 1)),
            )
        };
        if a != 0 && b != 0 {
            s.ticks[kind as usize] += b.saturating_sub(a);
            s.count[kind as usize] += 1;
        } else {
            left.push_back((pair, kind));
        }
    }
    s.pending = left;
}

/// The report's line.
pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    let mut s = STAMPS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = s.as_mut() else {
        return;
    };
    take(s);
    let ms: Vec<String> = (0..KINDS)
        .map(|k| {
            format!(
                "{} {:.1} ms in {:.1}",
                NAMES[k],
                s.ticks[k] as f64 * 1e3 / s.frequency as f64 / frames,
                s.count[k] as f64 / frames
            )
        })
        .collect();
    let all: u64 = s.ticks.iter().sum();
    tracing::info!(
        "the card's time in our own lists per frame (timestamps, sent ahead): {:.1} ms in all: {}; {} pair(s) still to read, {} lost",
        all as f64 * 1e3 / s.frequency as f64 / frames,
        ms.join(", "),
        s.pending.len(),
        s.lost,
    );
    s.ticks = [0; KINDS];
    s.count = [0; KINDS];
    s.lost = 0;
}
