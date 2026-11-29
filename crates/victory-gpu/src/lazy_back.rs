//! S4 wiring (inplace/S4.md): what lazy copy-back ([`crate::owner`]) needs
//! from the card side. Each card copy that claims pages is registered
//! here with its card buffer ([`register`]). A release fetches the claimed
//! bytes from that buffer on a copy queue of its own after the claiming
//! submission has run on the card ([`install`] gives `owner` these hooks
//! and watch's arming, writing and delivery).
//!
//! The registry keeps the copy's card buffer alive (a COM reference) until
//! its pages are released: a copy being dropped releases them first
//! (R7), and the fetch must still read its buffer then.

use std::collections::HashMap;
use std::sync::Mutex;

use windows::Win32::Foundation::{CloseHandle, HANDLE};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::System::Threading::CreateEventW;

use crate::owner::ConsumerId;
use crate::owner::Owner;

/// A registered copy: its card buffer, and the title memory it holds.
struct Entry {
    buffer: ID3D12Resource,
    start: usize,
    len: usize,
    /// The buffer's offset of `start` (`Shadow::res`).
    bias: u64,
    /// S3.1: a copy on the C4 table. Its bytes are fetched from the tiles of
    /// the pages (`crate::s31::tile_at`), not through `buffer` (the table:
    /// copies from it at 4 GiB and up read zeros, C4-PROBE.md).
    table: bool,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Entry {}

/// S3.1: copy `id` on the table, of title memory `[start, start + len)`,
/// may own pages from now on.
pub(crate) fn register_table(id: ConsumerId, table: &ID3D12Resource, start: usize, len: usize) {
    let mut copies = COPIES.lock().unwrap_or_else(|e| e.into_inner());
    copies
        .get_or_insert_with(HashMap::new)
        .entry(id)
        .or_insert_with(|| Entry {
            buffer: table.clone(),
            start,
            len,
            bias: 0,
            table: true,
        });
}

static COPIES: Mutex<Option<HashMap<ConsumerId, Entry>>> = Mutex::new(None);

/// Card copy `id` of title memory `[start, start + len)`, whose shaders
/// write `buffer`, may own pages from now on.
pub(crate) fn register(
    id: ConsumerId,
    buffer: &ID3D12Resource,
    start: usize,
    len: usize,
    bias: u64,
) {
    let mut copies = COPIES.lock().unwrap_or_else(|e| e.into_inner());
    copies
        .get_or_insert_with(HashMap::new)
        .entry(id)
        .or_insert_with(|| Entry {
            buffer: buffer.clone(),
            start,
            len,
            bias,
            table: false,
        });
}

/// Copy `id` is let go: its pages are released first (R7), then its card
/// buffer is let go here too.
pub(crate) fn dropped(id: ConsumerId) {
    let known = COPIES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|c| c.contains_key(&id));
    if !known {
        return;
    }
    crate::owner::release_all_of(id, crate::owner::Release::CopyDropped);
    if let Some(c) = COPIES.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        c.remove(&id);
    }
}

/// The fetch's queue, fence, event and read-back buffer.
struct Fetcher {
    queue: crate::copy_queue::CopyQueue,
    fence: ID3D12Fence,
    value: u64,
    event: HANDLE,
    back: Option<(ID3D12Resource, u64)>,
}

// SAFETY: D3D12 objects are free-threaded; the event is ours.
unsafe impl Send for Fetcher {}

impl Drop for Fetcher {
    fn drop(&mut self) {
        // SAFETY: our own event.
        unsafe {
            let _ = CloseHandle(self.event);
        }
    }
}

static FETCHER: Mutex<Option<Fetcher>> = Mutex::new(None);

/// Waits until the host's submission `submission` has run on the card.
fn wait(submission: u64) {
    if !crate::host::wait_host_fence(submission, 10_000) {
        tracing::error!(
            submission,
            "lazy copy-back: the claiming submission had not run after 10 s; its pages are fetched as they are"
        );
    }
}

/// Fetches `out.len()` bytes of title memory at `at` from `owner`'s card
/// copy.
fn fetch(owner: Owner, at: usize, out: &mut [u8]) -> bool {
    let (buffer, offset, table) = {
        let copies = COPIES.lock().unwrap_or_else(|e| e.into_inner());
        let Some(e) = copies.as_ref().and_then(|c| c.get(&owner.copy)) else {
            return false;
        };
        if at < e.start || at + out.len() > e.start + e.len {
            return false;
        }
        (e.buffer.clone(), (at - e.start) as u64 + e.bias, e.table)
    };
    let n = out.len() as u64;
    // The pieces to copy: (offset in the read-back, buffer, offset, bytes).
    let pieces: Vec<(u64, ID3D12Resource, u64, u64)> = if table {
        let page = crate::owner::PAGE;
        let mut v = Vec::new();
        let mut a = at;
        while a < at + out.len() {
            let to = (at + out.len()).min((a / page + 1) * page);
            let Some((tile_buffer, tile_at)) = crate::s31::tile_at(a) else {
                return false;
            };
            v.push(((a - at) as u64, tile_buffer, tile_at, (to - a) as u64));
            a = to;
        }
        v
    } else {
        vec![(0, buffer, offset, n)]
    };
    let Some(host) = crate::host::host() else {
        return false;
    };
    let mut f = FETCHER.lock().unwrap_or_else(|e| e.into_inner());
    if f.is_none() {
        let Some(queue) = crate::copy_queue::CopyQueue::new(&host.device) else {
            return false;
        };
        // SAFETY: plain object creation.
        let made = unsafe {
            (|| -> windows::core::Result<(ID3D12Fence, HANDLE)> {
                Ok((
                    host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
                    CreateEventW(None, false, false, None)?,
                ))
            })()
        };
        let Ok((fence, event)) = made else {
            return false;
        };
        *f = Some(Fetcher {
            queue,
            fence,
            value: 0,
            event,
            back: None,
        });
    }
    let f = f.as_mut().expect("made above");
    if f.back.as_ref().is_none_or(|(_, size)| *size < n) {
        let size = n.next_power_of_two().max(64 << 10);
        let Some(back) = host.read_back_buffer(size) else {
            return false;
        };
        f.back = Some((back, size));
    }
    let (back, _) = f.back.as_ref().expect("made above");
    f.value += 1;
    // SAFETY: live buffers (the registry's reference holds the card
    // buffer); our list, fence and event, one fetch at a time (the lock).
    let ran = unsafe {
        f.queue.run(
            back,
            pieces
                .iter()
                .map(|(to, from, offset, bytes)| (*to, from, *offset, *bytes)),
            &f.fence,
            f.value,
            f.event,
        )
    };
    if ran.is_err() {
        return false;
    }
    let mut mapped = std::ptr::null_mut();
    let range = D3D12_RANGE {
        Begin: 0,
        End: n as usize,
    };
    // SAFETY: a read-back buffer of ours, the copy into it done.
    unsafe {
        if back.Map(0, Some(&range), Some(&mut mapped)).is_err() || mapped.is_null() {
            return false;
        }
        std::ptr::copy_nonoverlapping(mapped.cast::<u8>(), out.as_mut_ptr(), out.len());
        back.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
    }
    true
}

/// Gives [`crate::owner`] its hooks, once, if lazy copy-back is on.
pub(crate) fn install() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    if !crate::owner::on() {
        return;
    }
    ONCE.call_once(|| {
        crate::owner::set_hooks(crate::owner::Hooks {
            wait,
            fetch,
            write: crate::watch::owner_write,
            arm: crate::watch::owner_arm,
            disarm: crate::watch::owner_disarm,
            written: crate::watch::owner_written,
        });
        tracing::info!(
            "lazy copy-back on (VICTORY_LAZY_BACK=1): shader writes to write-combined view memory the CPU has not written stay on the card until touched"
        );
    });
}
