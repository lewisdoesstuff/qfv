//! The bits of a record: its tag, its kind, and what a constant buffer view or
//! a view of placed memory keeps in it instead of a table entry.

use super::*;

pub(crate) const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");

/// A record is the tag and two words, `i` and `generation` (the host keeps
/// them as one 64-bit key per slot). The top two bits of `generation` say
/// what the other 62 bits are: 0, entry `i` of the table at that
/// generation; [`CONSTANT`], a constant buffer view, whole; [`PLACED`], a
/// view of placed memory: its address and the number of its shape.
pub(super) const KIND_SHIFT: u32 = 30;
/// Table generations stay below the kind bits (and above 0).
pub(super) const GENERATIONS: u32 = (1 << KIND_SHIFT) - 1;
pub(super) const CONSTANT: u32 = 1;
pub(super) const PLACED: u32 = 2;
/// Wave H8c: placed texture view (non-buffer resource: `resource[0] != 1`),
/// using the previously unused kind code `3` so `is_placed_texture` is a
/// 1-instruction register compare with zero `PLACED_FAST_SHARED` memory loads.
pub(super) const PLACED_TEX: u32 = 3;
/// Bits of a constant buffer view's address in its record: any address a
/// program can have. The 15 bits above them are its size.
pub(super) const CONSTANT_ADDRESS_BITS: u32 = 47;
/// Bits of a placed view's address in its record: placed memory is title
/// memory, which lies below 1 TiB. The 22 bits above them number its shape.
pub(super) const PLACED_ADDRESS_BITS: u32 = 40;
pub(super) const SHAPES: usize = 1 << (62 - PLACED_ADDRESS_BITS);

/// A view of placed memory without its address: whether it is unordered
/// access, the resource description, and the view's words but the two that
/// hold the address (10 and 11).
pub(super) type Shape = (bool, [u32; 14], [u32; 14]);

/// Whether constant buffer views and views of placed memory are named whole
/// in their records ([`Views`]). On by default; `VICTORY_VIEW_INLINE=0`
/// makes every view a table entry, as before.
pub(super) fn inline() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_INLINE").is_none_or(|v| v != "0"))
}

/// Views named whole in their records since the start: constant buffer
/// views, views of placed memory (for the memory line, which only
/// diagnostics builds have).
#[cfg(all(windows, feature = "diagnostics"))]
static NAMED_WHOLE: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Counts a view named whole (`kind` 0: a constant buffer view, 1: a
/// placed view) for [`NAMED_WHOLE`], from each thread's count every 256.
/// vk-render-words-opt (uProf 1761: `words_for` IPC 0.65, 9.3% L1 misses;
/// #1 on three of the five render workers in WPR 1763): a shared add on
/// every view bounced one line between the render workers. Nothing reads
/// it outside diagnostics builds, which alone count.
#[inline(always)]
pub(super) fn named_whole(kind: usize) {
    #[cfg(all(windows, feature = "diagnostics"))]
    {
        std::thread_local! {
            static HERE: std::cell::Cell<([u32; 2], u32)> = const { std::cell::Cell::new(([0; 2], 0)) };
        }
        let _ = HERE.try_with(|c| {
            let (mut counts, mut n) = c.get();
            counts[kind] += 1;
            n += 1;
            if n >= 256 {
                for (sum, k) in NAMED_WHOLE.iter().zip(&mut counts) {
                    sum.fetch_add(
                        u64::from(std::mem::take(k)),
                        std::sync::atomic::Ordering::Relaxed,
                    );
                }
                n = 0;
            }
            c.set((counts, n));
        });
    }
    #[cfg(not(all(windows, feature = "diagnostics")))]
    let _ = kind;
}

/// The two record words of the 62 bits `payload` of kind `kind`.
fn kind_words(kind: u32, payload: u64) -> [u32; 2] {
    [payload as u32, kind << KIND_SHIFT | (payload >> 32) as u32]
}

/// The 62 bits two record words carry beside their kind.
pub(super) fn payload(i: u32, generation: u32) -> u64 {
    u64::from(generation & GENERATIONS) << 32 | u64::from(i)
}

/// The record words that name the constant buffer view of `size` bytes at
/// `address` whole; `None` if they cannot: an address past 47 bits, or a
/// size of 16 KiB or more that is no multiple of 256 or reaches 4 MiB (the
/// size has 15 bits: bytes below 16 KiB, else units of 256 bytes). Such a
/// view is a table entry.
pub(crate) fn constant_words(address: u64, size: u32) -> Option<[u32; 2]> {
    if address >> CONSTANT_ADDRESS_BITS != 0 {
        return None;
    }
    let code = if size < 1 << 14 {
        u64::from(size)
    } else if size.is_multiple_of(256) && size >> 8 < 1 << 14 {
        1 << 14 | u64::from(size >> 8)
    } else {
        return None;
    };
    Some(kind_words(
        CONSTANT,
        code << CONSTANT_ADDRESS_BITS | address,
    ))
}

/// The constant buffer view [`constant_words`] named.
pub(super) fn constant_of(i: u32, generation: u32) -> View {
    let payload = payload(i, generation);
    let code = (payload >> CONSTANT_ADDRESS_BITS) as u32;
    let size = if code >> 14 == 0 {
        code
    } else {
        (code & 0x3fff) << 8
    };
    View::Constant(payload & ((1 << CONSTANT_ADDRESS_BITS) - 1), size)
}

/// A placed view's shape and its address.
pub(super) fn shape_of(unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> (Shape, u64) {
    let mut rest = [0u32; 14];
    rest[..10].copy_from_slice(&desc[..10]);
    rest[10..].copy_from_slice(&desc[12..]);
    (
        (unordered, *resource, rest),
        u64::from(desc[10]) | u64::from(desc[11]) << 32,
    )
}

/// The record words that name the view of placed memory at `address` with
/// shape number `shape` (`is_tex`: non-buffer resource, `resource[0] != 1`).
#[inline]
pub(super) fn placed_words(shape: u32, address: u64, is_tex: bool) -> [u32; 2] {
    let kind = if is_tex { PLACED_TEX } else { PLACED };
    kind_words(kind, u64::from(shape) << PLACED_ADDRESS_BITS | address)
}

/// The view the record words `words` name, if they name a live one (what
/// [`view`] finds at a slot holding them; P3's sync reads its records from
/// page copies).
pub(crate) fn view_of_words(words: [u32; 3]) -> Option<View> {
    let [tag, i, generation] = words;
    (tag == VIEW_TAG).then(|| view_at(i, generation)).flatten()
}

/// The 8 bytes that name the view of record words `words` exactly:
/// `generation << 32 | i`. Every view record is `[VIEW_TAG, i, generation]`
/// (an entry's index and generation, or a constant's or a placed view's
/// payload under its kind in the generation word's top bits), so two
/// records of ours with the same key are the same view. Only for words
/// whose tag is [`VIEW_TAG`].
pub(crate) fn record_key(words: [u32; 3]) -> u64 {
    u64::from(words[2]) << 32 | u64::from(words[1])
}

/// The constant buffer view record words `words` hold, if they hold one: as
/// [`view`] decodes them, a constant view being held whole in its words
/// (`VICTORY_AGAIN_RECORDS`: `draw::table_again` reads them from the records
/// the bind read already).
#[inline]
pub(crate) fn constant_addr_size(words: [u32; 3]) -> Option<(u64, u32)> {
    let [tag, i, generation] = words;
    if tag != VIEW_TAG || generation >> KIND_SHIFT != CONSTANT {
        return None;
    }
    let payload = payload(i, generation);
    let code = (payload >> CONSTANT_ADDRESS_BITS) as u32;
    let size = if code >> 14 == 0 {
        code
    } else {
        (code & 0x3fff) << 8
    };
    Some((payload & ((1 << CONSTANT_ADDRESS_BITS) - 1), size))
}

pub(crate) fn constant_in(words: [u32; 3]) -> Option<View> {
    let [tag, i, generation] = words;
    (tag == VIEW_TAG && generation >> KIND_SHIFT == CONSTANT).then(|| constant_of(i, generation))
}

/// What kind of view record words `words` hold (only for words whose tag
/// is [`VIEW_TAG`]): a table entry, a constant buffer view or a placed view.
#[cfg(windows)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RecordKind {
    Entry,
    Constant,
    Placed,
    Other,
}

#[cfg(windows)]
pub(crate) fn record_kind(words: [u32; 3]) -> RecordKind {
    match words[2] >> KIND_SHIFT {
        0 => RecordKind::Entry,
        CONSTANT => RecordKind::Constant,
        PLACED | PLACED_TEX => RecordKind::Placed,
        _ => RecordKind::Other,
    }
}

/// The record words at `handle` (tag, entry or address word, generation
/// word), as [`view`] reads them.
pub(crate) fn record_words(handle: u64) -> [u32; 3] {
    // SAFETY: as in `view`.
    unsafe { (handle as *const [u32; 3]).read_unaligned() }
}

/// Whether record words `words` still name the view they named when it
/// was looked up, without the lock (`crate::replay_cache`): a constant
/// buffer view or a placed view is held whole in its words (shapes are
/// never removed); an entry while [`LIVE`] says its generation is the
/// entry's. `false` when that cannot be told without the lock.
pub(crate) fn record_still_names(words: [u32; 3]) -> bool {
    let [tag, i, generation] = words;
    if tag != VIEW_TAG {
        return false;
    }
    match generation >> KIND_SHIFT {
        CONSTANT | PLACED | PLACED_TEX => true,
        0 => live(i) == Some(generation),
        _ => false,
    }
}
