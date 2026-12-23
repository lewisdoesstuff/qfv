//! The writes themselves: buffer descriptors and nulls into a slot, and the
//! pins that keep Class B title memory resident while a slot names it.

use super::*;

/// A descriptor naming title memory `title` (Class B only; Class A/C have no
/// sparse pages to pin or back) into `slot`, pinning it and letting go of what
/// the slot named before.
pub(super) fn put_buffer_fast(
    b: &Backend,
    slot: u32,
    desc: &BufferDesc,
    title: Option<Range>,
    was_image: bool,
    had_title: bool,
) -> bool {
    let mut t = 0;
    put_buffer_core(b, slot, desc, title, was_image, had_title, &mut t, false)
}

/// [`put_buffer_fast`] for [`xlat_apply`]: the heap's write and the pins'
/// part metered apart (`ap_write`, `ap_pin`) from `*t` on (an [`st_now`]),
/// which is left at the end.
#[inline]
pub(super) fn put_buffer_metered(
    b: &Backend,
    slot: u32,
    desc: &BufferDesc,
    title: Option<Range>,
    was_image: bool,
    had_title: bool,
    t: &mut u64,
) -> bool {
    put_buffer_core(b, slot, desc, title, was_image, had_title, t, true)
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn put_buffer_core(
    b: &Backend,
    slot: u32,
    desc: &BufferDesc,
    title: Option<Range>,
    was_image: bool,
    had_title: bool,
    t: &mut u64,
    metered: bool,
) -> bool {
    let written = b
        .heap
        .write_buffer_fast(&b.dev, slot, desc, title, was_image, had_title);
    if metered {
        *t = st(S_AP_WRITE, *t);
    }
    let _pins = metered.then(|| StEnd(S_AP_PIN, *t));
    match written {
        Ok(old) => {
            if title.is_some() {
                crate::vk_tex::sparse_dup::stamp(slot, crate::vk_tex::sparse_dup::kind_of(desc));
            }
            if old != title {
                // Wave 19E: `PageTable::pin`/`unpin` operate at 64 KiB page
                // granularity (`Range::start >> 16 .. (end - 1) >> 16`). Skip
                // both atomic page pin/unpin loops when the slot stays on the
                // exact same 64 KiB page span (common for per-frame ring buffers).
                let same_pages = old.zip(title).is_some_and(|(o, t)| {
                    !o.is_empty()
                        && !t.is_empty()
                        && (o.start >> 16) == (t.start >> 16)
                        && ((o.end - 1) >> 16) == ((t.end - 1) >> 16)
                });
                if !same_pages {
                    if let Some(t) = title {
                        slot_pin(b, t);
                    }
                    if let Some(old) = old {
                        slot_unpin(b, old);
                    }
                }
            }
            count(WRITTEN, 1);
            true
        }
        Err(e) => {
            refused(&e);
            false
        }
    }
}

/// A title slot now names Class B title range `t`: pinned for as long as
/// it does. Arch A Step 2 (`VICTORY_VK_CREATE_TIME_PIN`, `crate::create_pin`):
/// the view's `Create*` pinned it already, so nothing but a count (and with
/// `VICTORY_VK_CREATE_TIME_PIN_VERIFY=1` the check that its pages are
/// pinned).
#[inline(always)]
fn slot_pin(b: &Backend, t: Range) {
    if crate::create_pin::on() {
        crate::create_pin::skipped(1);
        if crate::create_pin::verify_on() {
            crate::create_pin::verify(b, t);
        }
        return;
    }
    b.engine.pin(t);
}

/// A title slot no longer names title range `o` (written over, nulled,
/// gone): its pin goes, unless create-time pins hold it ([`slot_pin`]).
#[inline(always)]
pub(super) fn slot_unpin(b: &Backend, o: Range) {
    if crate::create_pin::on() {
        crate::create_pin::skipped(1);
        return;
    }
    b.engine.unpin(o);
}

/// `VICTORY_VK_CREATE_TIME_PIN_VERIFY=1`'s sweep (`crate::create_pin`, cold,
/// every 10 s): `f` with each title slot's Class B title range.
pub(crate) fn title_slot_ranges(mut f: impl FnMut(Range)) {
    let Some(b) = active() else { return };
    for slot in 0..b.heap.slots.min(TITLE_SLOTS) {
        if let Some(t) = b.heap.title_of(slot) {
            f(t);
        }
    }
}

/// A null of `kind` into `slot`, letting go of what the slot named.
fn null_of(b: &Backend, slot: u32, kind: NullKind) -> bool {
    match b.heap.write_null(slot, kind) {
        Ok(old) => {
            if let Some(old) = old {
                slot_unpin(b, old);
            }
            true
        }
        Err(e) => {
            refused(&e);
            false
        }
    }
}

/// [`null_of`], counted as a null written for a record with nothing usable.
pub(super) fn put_null(b: &Backend, slot: u32, kind: NullKind) {
    if null_of(b, slot, kind) {
        count(NULLS, 1);
    }
}

pub(super) fn refused(e: &victory_vk::Error) {
    count(REFUSED, 1);
    static SAID: AtomicBool = AtomicBool::new(false);
    once(
        &SAID,
        || tracing::warn!(error = %e, "vk: a descriptor write was refused"),
    );
}
