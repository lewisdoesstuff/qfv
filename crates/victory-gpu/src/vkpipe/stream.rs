//! A pipeline stream's graphics state and input layout, as victory-decode
//! keeps them.

use super::*;

// --- the state of a stream ---------------------------------------------------------------------

/// The graphics state of a pipeline stream, as victory-decode keeps it (the
/// D3D12 path reads the same subobjects into its own types:
/// `GraphicsState::read`).
///
/// # Safety
/// `stream` points at `size` readable bytes of subobjects, each a type then
/// its data padded to 8 bytes, whose input layout (if any) names `NumElements`
/// elements with C-string semantic names.
pub(crate) unsafe fn read_stream(stream: *const u8, size: usize) -> PsoState {
    let mut state = PsoState::default();
    let mut at = 0;
    while at + 8 <= size {
        // SAFETY: inside the stream the caller passes.
        let kind = unsafe { stream.add(at).cast::<u32>().read_unaligned() };
        let Some((len, _)) = crate::pipeline::subobject(kind) else {
            break;
        };
        if at + len > size {
            break;
        }
        if kind == 12 {
            // SAFETY: a whole subobject of this kind lies at `at`.
            if let Some(elements) = unsafe { read_inputs(stream.add(at)) } {
                state.set_inputs(elements);
            }
        } else if let Some(n) = subobject_len(kind) {
            // SAFETY: the subobject's data is `n` bytes at +4, inside it.
            let data = unsafe { std::slice::from_raw_parts(stream.add(at + 4), n) };
            state.read(kind, data, crate::resource::target_format);
        }
        at += len;
    }
    state
}

/// The elements of an input layout subobject (`{type, pad, pointer,
/// count}`; each element `{name, index, format, slot, offset, class,
/// step rate}`, 32 bytes); `None` for a layout without a pointer or past
/// victory-decode's limit.
///
/// # Safety
/// `at` points at a whole input layout subobject.
unsafe fn read_inputs(at: *const u8) -> Option<Vec<InputElement>> {
    // SAFETY: the layout description is at +8.
    let (descs, count) = unsafe {
        (
            at.add(8).cast::<*const u8>().read_unaligned(),
            at.add(16).cast::<u32>().read_unaligned() as usize,
        )
    };
    if descs.is_null() || count > 64 {
        return None;
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        // SAFETY: the layout names `count` elements of 32 bytes.
        let e = unsafe { descs.add(i * 32) };
        // SAFETY: as above; a name is a C string.
        let name = unsafe { CStr::from_ptr(e.cast::<*const std::ffi::c_char>().read_unaligned()) }
            .to_bytes()
            .to_vec();
        // SAFETY: a word within the element.
        let word = |at: usize| unsafe { e.add(at).cast::<u32>().read_unaligned() };
        out.push(InputElement {
            name,
            index: word(8),
            format: word(12),
            slot: word(16),
            offset: word(20),
            class: word(24),
            step_rate: word(28),
        });
    }
    Some(out)
}
