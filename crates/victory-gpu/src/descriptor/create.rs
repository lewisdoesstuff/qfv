//! The device's view and sampler creation methods.

use super::*;

/// A description of `N` words, if the title passes one.
pub(super) fn words<const N: usize>(desc: *const [u32; N]) -> Option<[u32; N]> {
    // SAFETY: the title passes a description or null.
    (!desc.is_null()).then(|| unsafe { desc.read_unaligned() })
}

/// Arch A Step 2 (`VICTORY_VK_CREATE_TIME_PIN`, `crate::create_pin`): a view
/// made at `handle` pins its Class B range (and lets go of the handle's old
/// one) before its record is stored. One relaxed load when off.
#[inline(always)]
pub(super) fn create_pinned(handle: u64, view: &View) {
    #[cfg(windows)]
    if crate::create_pin::on() {
        crate::create_pin::created(handle, view);
    }
    #[cfg(not(windows))]
    let _ = (handle, view);
}

/// Device method.
pub(crate) extern "system" fn create_cbv(_: This, desc: *const [u32; 4], handle: u64) {
    if let Some([lo, hi, size, _]) = words(desc) {
        let address = u64::from(lo) | u64::from(hi) << 32;
        let view = View::Constant(address, size);
        create_pinned(handle, &view);
        record(handle, view);
    }
}

/// Device method.
pub(crate) extern "system" fn create_srv(
    _: This,
    resource: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    let view = View::Shader(resource as usize, object_view_words(desc, false));
    create_pinned(handle, &view);
    record(handle, view);
}

/// Device method.
pub(crate) extern "system" fn create_uav(
    _: This,
    resource: This,
    counter: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    let view = View::Unordered(
        resource as usize,
        counter as usize,
        object_view_words(desc, true),
    );
    create_pinned(handle, &view);
    record(handle, view);
}

/// Whether placed views are recorded with the words the title may leave
/// unwritten set to zero ([`placed_resource_words`], [`placed_view_words`];
/// on unless `VICTORY_PLACED_NORMALIZE=0`). Each such word that came in
/// with other bytes made the same view a new shape: run 598 kept ~740 new
/// shapes a second (733,000 after 14 minutes), toward the
/// 2^(62 - PLACED_ADDRESS_BITS) cap past which every placed view is a table
/// entry kept for the run (upstream: 34.9 million entries, 16.7 GB after
/// 70 minutes, at half the frame rate).
///
/// After trustno1-coder/VIctory-NVIDIA 4eead678b (the resource
/// description's padding; from JMAN730/project-flamingo b1e0cd1d) and
/// 144aca0fa (the view description's unused words), GPL-3.0, audited
/// (descriptor words only) and re-made here, with their tests.
fn placed_normalize() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PLACED_NORMALIZE").is_none_or(|v| v != "0"))
}

/// A placed resource description's named fields, its padding zero: words
/// 1 (after Dimension, before the 8-byte Alignment) and 13 (after Flags, to
/// 56 bytes) may be left unwritten by the title.
fn placed_resource_words(desc: *const [u32; 14]) -> Option<[u32; 14]> {
    Some(victory_decode::view::placed_resource_words(
        words(desc)?,
        placed_normalize(),
    ))
}

/// A placed view description with the words its kind does not use set to
/// zero. Words 0-9 are the PC's view description: for a shader resource
/// view the format, the dimension, the component mapping, a word of
/// padding (the union starts on 8 bytes) and the union's six words; for an
/// unordered access view the format, the dimension and the union's eight
/// words. Each dimension uses only the head of the union (D3D12_BUFFER_SRV,
/// D3D12_TEX2D_SRV and the like). Words 10 on (the address, the console's
/// own) are kept, and so is all of an unknown dimension.
fn placed_view_words(desc: *const [u32; 16], unordered: bool) -> Option<[u32; 16]> {
    Some(victory_decode::view::placed_view_words(
        words(desc)?,
        unordered,
        placed_normalize(),
    ))
}

/// The description of a view of a resource object, with the words its kind
/// does not use set to zero as a placed one's are ([`placed_view_words`]).
fn object_view_words(desc: *const [u32; 10], unordered: bool) -> Option<[u32; 10]> {
    let mut whole = [0; 16];
    whole[..10].copy_from_slice(&words(desc)?);
    let whole = victory_decode::view::placed_view_words(whole, unordered, placed_normalize());
    whole.first_chunk().copied()
}

/// Wave H14e: single cached gate combining the four immutable env switches
/// checked on every `create_placed_srv` / `create_placed_uav` call.
#[inline(always)]
fn placed_inline_fast() -> bool {
    static FAST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FAST.get_or_init(|| {
        inline()
            && !victory_shader::emit::record_buffers_on()
            && !victory_shader::emit::record_index_on()
            && !bindless::on()
    })
}

/// Wave H6d + Wave H14e: fast path for `create_placed_srv` / `create_placed_uav`
/// taking references to avoid redundant 120-byte struct copies and checking
/// one combined `OnceLock` gate.
#[inline]
fn record_placed(handle: u64, unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) {
    if handle == 0 {
        return;
    }
    // Arch A Step 2: as `create_pinned` (one relaxed load when off).
    #[cfg(windows)]
    if crate::create_pin::on() {
        crate::create_pin::created_placed(handle, unordered, resource, desc);
    }
    if placed_inline_fast() {
        let (shape, address) = shape_of(unordered, resource, desc);
        if address >> PLACED_ADDRESS_BITS == 0 {
            let table = shape_table();
            let memo = !table && crate::front_cache::on();
            let found = if table {
                let found = shape_find(&shape, crate::front_cache::shape_hash(&shape));
                crate::front_cache::count(if found.is_some() {
                    crate::front_cache::SHAPE_HIT
                } else {
                    crate::front_cache::SHAPE_MISS
                });
                found
            } else if memo {
                crate::front_cache::shape_get(&shape)
            } else {
                None
            };
            let number = found.or_else(|| {
                let known = views_read().shape_index.get(&shape).copied();
                let n = known.or_else(|| views_write().shape(shape));
                if let (Some(n), true) = (n, memo) {
                    crate::front_cache::shape_put(&shape, n);
                }
                n
            });
            if let Some(number) = number {
                named_whole(1);
                let [i, generation] = placed_words(number, address, resource[0] != 1);
                // SAFETY: the handle is a descriptor slot, at least 16 bytes.
                unsafe { store_record(handle, [VIEW_TAG, i, generation]) };
                #[cfg(windows)]
                mirror(handle);
                return;
            }
        }
    }
    record(handle, View::Placed(unordered, *resource, *desc));
}

/// Device methods 0x230 and 0x238: shader resource and unordered access
/// views of memory the title placed itself, `(resource desc, view desc,
/// handle)`.
pub(crate) extern "system" fn create_placed_srv(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if let (Some(resource), Some(desc)) = (
        placed_resource_words(resource),
        placed_view_words(desc, false),
    ) {
        record_placed(handle, false, &resource, &desc);
    }
}

pub(crate) extern "system" fn create_placed_uav(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if let (Some(resource), Some(desc)) = (
        placed_resource_words(resource),
        placed_view_words(desc, true),
    ) {
        record_placed(handle, true, &resource, &desc);
    }
}

/// Device method.
pub(crate) extern "system" fn create_sampler(_: This, desc: *const [u32; 13], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::Sampler(desc));
    }
}

/// Device method 0x1e8.
pub(crate) extern "system" fn create_sampler_x(_: This, desc: *const [u32; 27], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::ConsoleSampler(desc));
    }
}
