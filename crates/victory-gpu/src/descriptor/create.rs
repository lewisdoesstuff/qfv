//! The device's view and sampler creation methods.

use super::*;

mod buffers;
#[cfg(windows)]
mod fixed;
#[cfg(windows)]
pub(crate) use fixed::FixedSrv;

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
    #[cfg(windows)]
    let _up = lock_ceiling();
    if let Some([lo, hi, size, _]) = words(desc) {
        let address = u64::from(lo) | u64::from(hi) << 32;
        let view = View::Constant(address, size);
        create_pinned(handle, &view);
        if handle != 0
            && quick()
            && let Some(words) = constant_words(address, size)
        {
            named_whole(0);
            made(handle, words, view);
            return;
        }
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
    #[cfg(windows)]
    let _up = lock_ceiling();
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
    #[cfg(windows)]
    let _up = lock_ceiling();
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

/// Wave H14e: single cached gate combining the two immutable env switches
/// checked on every `create_placed_srv` / `create_placed_uav` call.
#[inline(always)]
fn placed_inline_fast() -> bool {
    static FAST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FAST.get_or_init(|| inline() && !bindless::on())
}

/// Whether a view that its record names whole is made with what its call knows
/// (`VICTORY_PLACED_QUICK`, on; `=0`: as before): a placed buffer's shape number
/// from [`buffers`], and the host's descriptor from the view itself, not read
/// back from the record just stored.
#[inline(always)]
fn quick() -> bool {
    static AS_USUAL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    crate::toggled!("VICTORY_PLACED_QUICK", on)
        && *AS_USUAL.get_or_init(|| placed_normalize() && placed_inline_fast())
}

/// Stores the record that names `view` whole, and makes its host descriptor if
/// `handle` is in a shader-visible heap.
#[inline]
fn made(handle: u64, [i, generation]: [u32; 2], view: View) {
    let words = [VIEW_TAG, i, generation];
    // SAFETY: the handle is a descriptor slot, at least 16 bytes.
    unsafe { store_record(handle, words) };
    #[cfg(windows)]
    if let Some((heap, index)) = shader_slot(handle)
        && crate::vkdesc::selected()
    {
        heap.mirror_made(index, words, view);
    }
    #[cfg(not(windows))]
    let _ = view;
}

/// The number of `shape`, a new one if it is not there yet (`None`: there is no
/// room).
fn numbered(shape: Shape) -> Option<u32> {
    shape_find(&shape, crate::front_cache::shape_hash(&shape)).or_else(|| {
        let known = views_read().shape_index.get(&shape).copied();
        known.or_else(|| views_write().shape(shape))
    })
}

/// Returns `true` when `address` is known not to be `Class::Section`
/// (Class B): either it lies inside the `0x8404` Class A `InPlace` ring (two
/// relaxed/acquire loads, skipping `vk_if_made()` and `engine.home_class()`),
/// or the memory engine explicitly reports a class other than `Section`.
#[cfg(windows)]
#[inline(always)]
pub(super) fn in_ring_or_not_b(address: u64) -> bool {
    if crate::vram_home::vk_ring_bounds()
        .is_some_and(|(lo, hi)| (address as usize) >= lo && (address as usize) < hi)
    {
        return true;
    }
    crate::backend::vk_if_made()
        .is_some_and(|b| b.engine.home_class(address) != Some(victory_mem::Class::Section))
}

/// Fast path for `create_cbv` (used by `desc_ring_hook::cbv`): writes the
/// 12-byte inline CBV descriptor directly into a CPU-only heap slot with no
/// lock, no `store_record` byte-packing, and a ring fast-path for `create_pin`.
///
/// Returns `false` when the caller should fall back to [`create_cbv`] (null
/// handle, `!quick()`, non-inlineable address/size, or shader-visible heap).
///
/// # Safety
/// `handle` is null or a writable descriptor slot of at least 12 bytes.
#[cfg(windows)]
#[inline]
pub(crate) unsafe fn cbv_quick_write(handle: u64, address: u64, size: u32) -> bool {
    if handle == 0 || !quick() {
        return false;
    }
    let Some([i, generation]) = constant_words(address, size) else {
        return false;
    };
    if shader_slot(handle).is_some() {
        return false;
    }
    if crate::create_pin::on() {
        if in_ring_or_not_b(address) {
            crate::create_pin::clear_not_b(handle);
        } else {
            crate::create_pin::created(handle, &View::Constant(address, size));
        }
    }
    named_whole(0);
    let words = [VIEW_TAG, i, generation];
    // (Not `store_record`: `shader_slot(handle)` was checked above, so this
    // handle lies in no shader-visible heap.)
    // SAFETY: the caller's.
    unsafe { (handle as *mut [u32; 3]).write_unaligned(words) };
    true
}

/// `crate::create_pin::created_placed` of a buffer. Only class B memory is
/// pinned, and nearly all of these views are of other memory: they let go of
/// what the handle held, as a texture's do, without a whole view being planned.
#[cfg(windows)]
#[inline]
fn pin_buffer(handle: u64, unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) {
    let view = desc.first_chunk().and_then(|words| {
        let v = if unordered {
            victory_decode::view::uav_buffer(words)
        } else {
            victory_decode::view::srv_buffer(words)
        };
        // (A typed view's plan has more to say.)
        (v.stride > 0 || v.raw).then_some(v)
    });
    let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    let elsewhere = view
        .and_then(|v| v.range(base))
        .is_some_and(|(at, _)| in_ring_or_not_b(at));
    if elsewhere {
        crate::create_pin::clear_not_b(handle);
    } else {
        crate::create_pin::created_placed(handle, unordered, resource, desc);
    }
}

/// A view of a placed buffer below 1 TiB, made without its whole shape. False:
/// it is no such view, nothing done.
#[inline]
fn placed_buffer(handle: u64, unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> bool {
    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    if address >> PLACED_ADDRESS_BITS != 0 {
        return false;
    }
    let Some(key) = buffers::key(unordered, resource, desc) else {
        return false;
    };
    // The words that the title may leave unwritten, zero.
    let whole = || {
        (
            victory_decode::view::placed_resource_words(*resource, true),
            victory_decode::view::placed_view_words(*desc, unordered, true),
        )
    };
    // The number's line is seldom in this core's caches: it comes while the
    // memory is pinned. (Pinned for nothing if there is no number, and then once
    // more: a handle's pin is of what it was last given.)
    let at = buffers::Place::of(&key);
    at.prefetch();
    #[cfg(windows)]
    if crate::create_pin::on() {
        pin_buffer(handle, unordered, resource, desc);
    }
    let number = at.find(&key).or_else(|| {
        #[cfg(windows)]
        let _up = lock_ceiling();
        let (resource, desc) = whole();
        let n = numbered(shape_of(unordered, &resource, &desc).0)?;
        at.keep(&key, n);
        Some(n)
    });
    let Some(number) = number else {
        return false;
    };
    named_whole(1);
    let words = placed_words(number, address, false);
    #[cfg(windows)]
    if let Some((heap, index)) = shader_slot(handle) {
        let _up = lock_ceiling();
        let rec = [VIEW_TAG, words[0], words[1]];
        // SAFETY: the handle is a descriptor slot, at least 16 bytes.
        unsafe { store_record(handle, rec) };
        if crate::vkdesc::selected() {
            let (resource, desc) = whole();
            heap.mirror_made(index, rec, View::Placed(unordered, resource, desc));
        }
        return true;
    }
    // SAFETY: the handle is a descriptor slot, at least 16 bytes.
    unsafe { store_record(handle, [VIEW_TAG, words[0], words[1]]) };
    true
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
    let far = desc[11] >> (PLACED_ADDRESS_BITS - 32) != 0;
    if far && quick() {
        // At a texture handle: a table entry.
        if let Some([i, generation]) = entry_found(unordered, resource, desc) {
            // SAFETY: the handle is a descriptor slot, at least 16 bytes.
            unsafe { store_record(handle, [VIEW_TAG, i, generation]) };
            #[cfg(windows)]
            mirror(handle);
            return;
        }
    } else if placed_inline_fast() {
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
    if handle != 0 && quick() {
        // SAFETY: the title passes descriptions or null, of words.
        let given = unsafe { (resource.as_ref(), desc.as_ref()) };
        if let (Some(resource), Some(desc)) = given
            && placed_buffer(handle, false, resource, desc)
        {
            return;
        }
    }
    if let (Some(resource), Some(desc)) = (
        placed_resource_words(resource),
        placed_view_words(desc, false),
    ) {
        #[cfg(windows)]
        let _up = lock_ceiling();
        record_placed(handle, false, &resource, &desc);
    }
}

/// [`create_placed_srv`] at a texture handle for the mip hooks: the record is in
/// the slot when this returns, its host descriptor by the next submit
/// ([`late_mirror`]).
///
/// # Safety
/// `handle` is a descriptor slot the title owns.
#[cfg(windows)]
pub(crate) unsafe fn create_placed_srv_late(resource: &[u32; 14], desc: &[u32; 16], handle: u64) {
    let far = desc[11] >> (PLACED_ADDRESS_BITS - 32) != 0;
    if handle == 0 || !far || !quick() || !late_mirror::on() || shader_slot(handle).is_none() {
        create_placed_srv(std::ptr::null_mut(), resource, desc, handle);
        return;
    }
    let _up = lock_ceiling();
    let resource = victory_decode::view::placed_resource_words(*resource, true);
    let desc = victory_decode::view::placed_view_words(*desc, false, true);
    if crate::create_pin::on() {
        crate::create_pin::created_placed(handle, false, &resource, &desc);
    }
    let [i, generation] = entry_found(false, &resource, &desc)
        .unwrap_or_else(|| words_for(View::Placed(false, resource, desc)));
    // SAFETY: the caller's.
    unsafe { store_record(handle, [VIEW_TAG, i, generation]) };
    late_mirror::push(handle);
}

pub(crate) extern "system" fn create_placed_uav(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if handle != 0 && quick() {
        // SAFETY: the title passes descriptions or null, of words.
        let given = unsafe { (resource.as_ref(), desc.as_ref()) };
        if let (Some(resource), Some(desc)) = given
            && placed_buffer(handle, true, resource, desc)
        {
            return;
        }
    }
    if let (Some(resource), Some(desc)) = (
        placed_resource_words(resource),
        placed_view_words(desc, true),
    ) {
        #[cfg(windows)]
        let _up = lock_ceiling();
        record_placed(handle, true, &resource, &desc);
    }
}

/// Device method.
pub(crate) extern "system" fn create_sampler(_: This, desc: *const [u32; 13], handle: u64) {
    #[cfg(windows)]
    let _up = lock_ceiling();
    if let Some(desc) = words(desc) {
        record(handle, View::Sampler(desc));
    }
}

/// Device method 0x1e8.
pub(crate) extern "system" fn create_sampler_x(_: This, desc: *const [u32; 27], handle: u64) {
    #[cfg(windows)]
    let _up = lock_ceiling();
    if let Some(desc) = words(desc) {
        record(handle, View::ConsoleSampler(desc));
    }
}

#[cfg(test)]
mod tests;
