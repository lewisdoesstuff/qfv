//! The title's wave heights, read from the PC's memory.
//!
//! The title floats boats and feet on heights that its card computes: three
//! cascades of 256x256 `R32_FLOAT` surfaces, each for five moments in time.
//! Its CPU samples them texel by texel, 32 texels a sample. The surfaces lie in
//! memory that the card shares, which on a PC is the card's own, behind PCIe:
//! each texel is a read that no cache holds. That took 2.6 thread-ms a frame
//! at the house, and more at sea.
//!
//! QFV writes those surfaces itself: it reads each one back from the card into
//! host memory and copies it to where the title looks (victory-gpu's
//! `vk_texback`). So the bytes are at hand. This hook keeps them:
//!
//! - The title keeps one pointer to each surface's bytes ([`TABLE`]), written
//!   when the surface is made ([`MADE`]) and read at each query. The hook lets
//!   it be written and notes the surface's address.
//! - Each time a surface lands, [`landed`] copies it into the one of two
//!   buffers that the pointer does not name, and then points the pointer at it.
//!   The copy in the card's memory is made as before.
//!
//! **Staleness** is what it was: the pointer moves when the landing would have
//! been visible. **Tearing** gets better: a query that has read the pointer
//! keeps a whole surface, which is written again two landings later (a
//! moment's surface is made again only after its time has passed). **Freed
//! memory** is no longer read at all, since the buffers are never freed.
//!
//! A surface of another shape, or one made anywhere else, is left alone.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering, Ordering::Relaxed};

use super::{Class, Draft, Hook, Refused, title};

pub static HOOK: Hook = Hook {
    name: "wave-shadow",
    switch: "VICTORY_HOOK_WAVE_SHADOW",
    class: Class::Parity,
    what: "wave heights: the title reads them from host memory, not from the card's",
    plan,
    live: Some(&LIVE),
    report: Some(report),
};

static LIVE: AtomicBool = AtomicBool::new(true);

/// The jump that ends the making of a surface with a CPU pointer:
/// `made(rcx view, rdx texture)`, its only caller.
const MADE: usize = 0x1BC_5A67;
const MADE_CODE: [u8; 5] = [0xE9, 0xC4, 0xD3, 0x41, 0x00];
const MADE_FN: usize = 0x1FE_2E30;

/// The surfaces' records: cascades of [`MOMENTS`], and in each record its
/// CPU view.
const TABLE: usize = 0xA91_D450;
const CASCADES: usize = 3;
const MOMENTS: usize = 5;
const RECORD: usize = 0x30;
const VIEW: usize = 0x10;
const SURFACES: usize = CASCADES * MOMENTS;

/// The title's two windows on the same memory: the one its CPU uses, their
/// size, and the one the card's addresses lie in.
const WINDOWS: [usize; 3] = [0x9E1_DAC0, 0x9E1_DAC8, 0x9E1_DAD0];

/// The CPU view in a record.
#[repr(C)]
struct View {
    texture: usize,
    bytes: AtomicUsize,
    texel: u32,
    width: u32,
    height: u32,
}

const SIDE: u32 = 256;
const TEXEL: u32 = 4;
/// A surface's bytes: rows without gaps.
pub const SIZE: usize = (SIDE * SIDE * TEXEL) as usize;

/// What is known of one surface.
struct Surface {
    /// Its address as the title's CPU has it (0: none), and as the card has
    /// it.
    at: usize,
    card: usize,
    /// The address of the pointer.
    pointer: usize,
    buffers: [Option<&'static mut [u8]>; 2],
    next: usize,
}

static KNOWN: [Mutex<Surface>; SURFACES] = [const {
    Mutex::new(Surface {
        at: 0,
        card: 0,
        pointer: 0,
        buffers: [None, None],
        next: 0,
    })
}; SURFACES];

static LANDED: AtomicU64 = AtomicU64::new(0);

fn plan(d: &mut Draft, _: &str) -> Result<String, Refused> {
    let hook = made as *const () as usize;
    d.retarget("wave surface made", MADE, MADE_CODE, hook)?;
    let kib = 2 * SURFACES * SIZE / 1024;
    Ok(format!("{SURFACES} surfaces, {kib} KiB"))
}

fn report() -> String {
    format!("{} surfaces landed in host memory", LANDED.load(Relaxed))
}

/// Which surface the view at `view` belongs to, for a table at `table`.
fn surface(table: usize, view: usize) -> Option<usize> {
    let off = view.checked_sub(table + VIEW)?;
    (off % RECORD == 0 && off / RECORD < SURFACES).then_some(off / RECORD)
}

/// In place of the title's function: runs it, and notes a wave surface.
extern "win64" fn made(view: usize, texture: usize) {
    let i = surface(title(TABLE), view);
    if let Some(i) = i {
        // From here to the note below no landing of the surface that was here
        // may write the pointer.
        KNOWN[i].lock().unwrap_or_else(|e| e.into_inner()).at = 0;
    }
    // SAFETY: the title's own function, called as it was called here.
    let run: extern "win64" fn(usize, usize) = unsafe { std::mem::transmute(title(MADE_FN)) };
    run(view, texture);
    let Some(i) = i else {
        return;
    };
    // SAFETY: a record of the title's table, written just now by this thread.
    let v = unsafe { &*(view as *const View) };
    let at = v.bytes.load(Relaxed);
    let ours = texture != 0 && (v.texel, v.width, v.height) == (TEXEL, SIDE, SIDE);
    let mut known = KNOWN[i].lock().unwrap_or_else(|e| e.into_inner());
    known.at = if ours { at } else { 0 };
    known.card = card_address(at);
    known.pointer = std::ptr::from_ref(&v.bytes) as usize;
}

/// The card's address for the CPU's address `at`: the title maps the one
/// window onto the other.
fn card_address(at: usize) -> usize {
    // SAFETY: words of the title's `.data`, set before any texture is made.
    let [cpu, size, card] = WINDOWS.map(|w| unsafe { *(title(w) as *const usize) });
    match at.checked_sub(cpu) {
        Some(off) if off < size => card + off,
        _ => at,
    }
}

/// A texture's bytes, whole and in the title's layout, have landed at the
/// title address `at` (the CPU's or the card's).
pub fn landed(at: usize, bytes: &[u8]) {
    if at == 0 || bytes.len() != SIZE {
        return;
    }
    for known in &KNOWN {
        let mut known = known.lock().unwrap_or_else(|e| e.into_inner());
        if known.at != 0 && (at == known.at || at == known.card) {
            // SAFETY: the pointer in the title's `.data`, noted when it was
            // written; the title reads it whole.
            unsafe { take(&mut known, bytes, LIVE.load(Relaxed)) };
            return;
        }
    }
}

/// Keeps `bytes` and shows them to the title (`on`), or shows it its own
/// memory again.
///
/// # Safety
/// `known.pointer` is the address of a live, aligned pointer.
unsafe fn take(known: &mut Surface, bytes: &[u8], on: bool) {
    // SAFETY: the caller's promise.
    let pointer = unsafe { &*(known.pointer as *const AtomicUsize) };
    if !on {
        pointer.store(known.at, Ordering::Release);
        return;
    }
    let spare = known.next;
    let buffer = known.buffers[spare].get_or_insert_with(|| Box::leak(vec![0; SIZE].into()));
    buffer.copy_from_slice(bytes);
    // The bytes first, then the pointer to them.
    pointer.store(buffer.as_ptr() as usize, Ordering::Release);
    known.next = 1 - spare;
    LANDED.fetch_add(1, Relaxed);
}

/// Whether surfaces are to be handed to [`landed`].
pub fn wanted() -> bool {
    super::installed().contains(&HOOK.name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_are_the_tables_and_nothing_else() {
        let table = 0x1000;
        assert_eq!(surface(table, table + 0x10), Some(0));
        assert_eq!(surface(table, table + 0x10 + 0xF0), Some(5), "cascade 1");
        assert_eq!(surface(table, table + 0x10 + 14 * 0x30), Some(14));
        assert_eq!(surface(table, table + 0x10 + 15 * 0x30), None);
        assert_eq!(surface(table, table + 0x18), None);
        assert_eq!(surface(table, table), None);
        assert_eq!(std::mem::offset_of!(View, bytes), 8);
        assert_eq!(std::mem::offset_of!(View, height), 0x18);
    }

    #[test]
    fn a_landing_never_writes_the_buffer_that_is_shown() {
        let title = [1u8; 4];
        let pointer = AtomicUsize::new(title.as_ptr() as usize);
        let mut known = Surface {
            at: title.as_ptr() as usize,
            card: 0,
            pointer: std::ptr::from_ref(&pointer) as usize,
            buffers: [None, None],
            next: 0,
        };
        let shown = |p: &AtomicUsize| {
            // SAFETY: a buffer of `SIZE` bytes that is never freed.
            unsafe { std::slice::from_raw_parts(p.load(Relaxed) as *const u8, SIZE) }
        };
        let mut seen = vec![];
        for k in 1..=4u8 {
            let before = pointer.load(Relaxed);
            // SAFETY: `pointer` outlives the call.
            unsafe { take(&mut known, &vec![k; SIZE], true) };
            assert_ne!(pointer.load(Relaxed), before);
            assert!(shown(&pointer).iter().all(|&b| b == k));
            if k > 1 {
                // What a query still reads is the landing before, whole.
                // SAFETY: as above.
                let old = unsafe { std::slice::from_raw_parts(before as *const u8, SIZE) };
                assert!(old.iter().all(|&b| b == k - 1));
            }
            seen.push(pointer.load(Relaxed));
        }
        assert_eq!(
            (seen[0], seen[1]),
            (seen[2], seen[3]),
            "two buffers in turn"
        );
        // Turned off: the title's own memory again.
        // SAFETY: as above.
        unsafe { take(&mut known, &vec![9; SIZE], false) };
        assert_eq!(pointer.load(Relaxed), known.at);
    }
}
