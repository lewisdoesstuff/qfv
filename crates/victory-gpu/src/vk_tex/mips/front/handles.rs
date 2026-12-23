//! Handles handed out and released for the title's mip classes, and the
//! premises that are said when they turn out wrong.

use super::*;

/// What a premise of these replacements that turns out wrong looks like;
/// each said once (a release build prints them).
#[derive(Clone, Copy)]
pub(super) enum Warn {
    /// A value the title gives back, or asks about, as a handle is not one.
    NotHandle,
    /// A small handle given back with no size counted for it, or at another
    /// size than it was counted at.
    SmallCount,
    /// `tex_get_gpu_address` asked of a texture whose memory is a mip
    /// handle.
    AddressOfHandle,
    /// A view at a handle through the alias-format path.
    ViewOfHandle,
    /// The CPU reader's texture: none, its memory no handle, or a handle
    /// not handed out for a CPU reader.
    Reader,
    /// The reader's plain image does not fit the item.
    ReaderImage,
    /// A loaded texture placed with no memory, or with a handle already in
    /// its memory field: no handle is handed out for it.
    LoadedMemory,
    /// A level's plain image from the layer does not have the measures of
    /// the layout it is laid out by.
    LoadedImage,
    /// A readback item of a loaded texture with a GPU copy destination
    /// (+0x50): the title recorded a copy from the handle.
    LoadedCopy,
    /// A CPU sampler view's layout from the title (`g_tex_cpu_view_layouts_q`)
    /// missing, or for other measures than its texture's level.
    ViewLayout,
    /// The colour ramp's texture is no loaded handle's, or has no plain
    /// image (a resource object).
    RampTexture,
}

static WARNED: [AtomicBool; 11] = [const { AtomicBool::new(false) }; 11];

pub(super) fn warn(kind: Warn, what: impl FnOnce() -> String) {
    if !WARNED[kind as usize].swap(true, Ordering::Relaxed) {
        tracing::warn!("mips: {}", what());
    }
}

/// A branch of the title's function that is not transcribed (each named
/// where it stands): one its callers cannot reach, or one where the title
/// itself stops at a breakpoint. Said, then the process stops.
pub(super) fn unreached(address: u64, what: &str) -> ! {
    tracing::error!(
        "mips: the title's branch at {address:#x} was reached ({what}), which is not transcribed; stopping"
    );
    std::process::abort()
}

/// The size each small whole handle was counted at.
static SMALL: LazyLock<Mutex<HashMap<u64, u32>>> = LazyLock::new(|| Mutex::new(HashMap::new()));

/// The handles handed out for the title's CPU reader.
pub(super) static CPU_READ: LazyLock<Mutex<HashSet<u64>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));

/// The title's test at a release: a rounded size that is not a multiple
/// of 64 KiB is a small range (`(u16)size != 0`).
pub(super) fn small(size: u32) -> bool {
    size as u16 != 0
}

/// A handle for the class's texture at `texinfo`: `kind`, from level entry
/// `first`, of `size` bytes asked; `hash` the texinfo's name hash.
pub(super) fn hand_out(
    t: &At,
    kind: Kind,
    texinfo: usize,
    class: Class,
    first: u32,
    size: u32,
    hash: u64,
) -> u64 {
    let mut desc = Block::<56>::new();
    t.d3d_desc(&mut desc, class.desc(), 8);
    let cpu_read = hash == t.m.globals.readback_hash;
    // The title's view of a cube in a whole range names level 0 of the
    // description shifted to the range's first level
    // (`desc_rewrite_texture_srv_mip_range` 0x144ECC67F, 0x144ECC6C6): the
    // range's bytes are that image. The description's array size (+4), kind
    // (+6, 2 a cube), levels (+0xA) and flags (+0xC, +0xD), as the view
    // writer reads them from the texture's copy.
    let d = class.desc();
    // SAFETY: the class entry's description.
    let (array, dim, levels, flags12, flags13) = unsafe {
        (
            get::<u16>(d + 4),
            get::<u8>(d + 6),
            get::<u8>(d + 0xA),
            get::<u8>(d + 0xC),
            get::<i8>(d + 0xD),
        )
    };
    let shifted = kind == Kind::Whole
        && dim == 2
        && array < 7
        && flags13 >= 0
        && flags12 & 0x10 == 0
        && first != u32::from(levels).wrapping_sub(1);
    let range = Range {
        kind,
        texinfo,
        // SAFETY: the class entry's first qword.
        class: unsafe { get(class.0) },
        desc: std::array::from_fn(|i| desc.get32(4 * i)),
        first,
        size: u64::from(size),
        cpu_read,
        shifted,
        content: t.content(texinfo),
    };
    let handle = layer::hand_out(&range);
    if cpu_read {
        CPU_READ
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(handle);
    }
    handle
}

/// A whole handle of `size` (rounded) bytes, counted: a small one at its
/// size into `counter`.
pub(super) fn hand_out_whole(
    t: &At,
    texinfo: usize,
    class: Class,
    first: u32,
    size: u32,
    hash: u64,
    counter: &mut i32,
) -> u64 {
    let handle = hand_out(t, Kind::Whole, texinfo, class, first, size, hash);
    if small(size) {
        SMALL
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(handle, size);
        *counter = counter.wrapping_add(size as i32);
    }
    handle
}

/// Releases `handle`, a whole range the title gives back at `size`
/// (rounded) bytes: the bytes it was counted at if it is small, None if
/// not.
pub(super) fn release_whole(handle: u64, size: u32) -> Option<u32> {
    if !layer::is_handle(handle) {
        warn(Warn::NotHandle, || {
            format!("a whole range given back is no handle ({handle:#x})")
        });
        return None;
    }
    let counted = SMALL
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&handle);
    CPU_READ
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&handle);
    layer::release(handle);
    match counted {
        Some(bytes) if bytes != size => {
            warn(Warn::SmallCount, || {
                format!("a small handle given back at {size:#x} bytes was counted at {bytes:#x}")
            });
            Some(bytes)
        }
        Some(bytes) => Some(bytes),
        None if small(size) => {
            warn(Warn::SmallCount, || {
                format!("a small handle given back at {size:#x} bytes was not counted")
            });
            Some(size)
        }
        None => None,
    }
}

/// Releases an in-place handle.
pub(super) fn release_in_place(handle: u64) {
    if !layer::is_handle(handle) {
        warn(Warn::NotHandle, || {
            format!("an in-place range given back is no handle ({handle:#x})")
        });
        return;
    }
    CPU_READ
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&handle);
    layer::release(handle);
}

/// The in-place handle `handle` holds the levels from entry `first` on.
pub(super) fn set_levels(handle: u64, first: u32) {
    if layer::is_handle(handle) {
        layer::set_levels(handle, first);
    } else {
        warn(Warn::NotHandle, || {
            format!("an in-place texture's memory is no handle ({handle:#x})")
        });
    }
}
