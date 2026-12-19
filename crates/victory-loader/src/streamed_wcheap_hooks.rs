//! The title's statements of final memory, heard through detours of its
//! own functions (`VICTORY_VK_STREAMED_FINALS`, `VICTORY_VK_WCHEAP_FINALS`;
//! victory-mem `finals`, victory-hle `xmem/finals.rs`).
//!
//! Ported from LARP (GPL-3.0): the offsets, entry bytes and meanings are
//! `crates/larp-game/src/hooks.rs` (`StreamedChunks`, `WcHeapWrites`,
//! `Pieces::create`/`lock`) for game_scarlett_master.exe 1.0.2.1 (BLAKE3
//! b99f876b74d4a77f…); the hooks follow `apps/larp/src/hooks.rs`
//! (`streamed_final`, `wcheap_final`) and `apps/larp/src/pieces.rs`
//! (`create`); the detour is `crates/larp-loader/src/detour.rs`. Any other
//! build is left alone (its entry bytes are compared before anything is
//! written, and the build's hash first).
//!
//! **The streaming pager** (image offsets):
//! - `xmem_pager_writeback_ranges_if_unaliased_q(map)` (+0x50f75c0): every
//!   store's place function ends with it, on the placed resource's map; on
//!   the console it writes the physical chunks' lines back when the pager's
//!   two windows are one. From then on the chunks are final ([`Events::placed`]).
//!   The map: byte +0 the virtual chunks' count, +1 the physical chunks',
//!   chunks of 24 bytes `{source, destination, size}` from +16, the
//!   physical ones after the virtual ones; a destination is a window-A
//!   address.
//! - `xmem_stream_free_single_chunk_q(address, size, is_physical)`
//!   (+0x4f8eb60) and `xmem_resource_map_release_q(manager, map)`
//!   (+0x4f8ea40, chunks under 0x801 bytes and maps with a page count at +2
//!   go back through it alone): a physical chunk goes back to the pager
//!   ([`Events::released`], before the title's function runs).
//! - The windows' globals: A's base +0x9e1dac0, the size +0x9e1dac8, B's
//!   base +0x9e1dad0.
//!
//! **The write-combined heap**:
//! - `gbuf_create_resource(buf, init) -> byte` (+0x6dc20): the buffer's
//!   memory is allocated when `init` is null or its +0x10 is 0, and `init`'s
//!   +0 source (+8 bytes) is copied in ([`Events::created`], after it).
//! - `tex_lock(lock) -> byte` (+0x5121690): points the lock at the memory
//!   ([`Events::locked`], after it returns true, before the title has the
//!   pointer). `gbuf_ring_lock_write` (+0x5121550) sets a ring member and
//!   mode 2 and jumps to it, so it needs no detour of its own.
//! - `tex_unlock(lock)` (+0x4e8abe0): the end of every write window
//!   ([`Events::unlocking`], before it runs).
//! - `gbuf_release_parts(parts)` (+0x4fafe10): the buffer's memory goes back
//!   ([`Events::parts_released`], before it runs).
//!
//! The lock (`rage_tex_lock`): +0 the pointer, +0x18 the size (dword), +0x30
//! the resource, +0x3C the mode (1 read, 2 write, 3 read-write, 4 discard,
//! 5 no-overwrite). The buffer (`rage_gpu_buffer`): +8 the count (dword),
//! +0xC the stride (low 12 bits), +0xE the bind, +0x10 mem_flags (cpu_kind
//! bits 0-1, bit 2 memory it owns), +0x18 the memory.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

/// The build the offsets are for (the start of its BLAKE3, hexadecimal).
pub const BUILD_1_0_2_1: &str = "b99f876b74d4a77f";

/// A title function to detour.
#[derive(Debug, Clone, Copy)]
pub struct Function {
    pub name: &'static str,
    /// Its offset in the image.
    pub rva: usize,
    /// Its first whole instructions (five bytes or more): what the jump
    /// displaces, compared first. None is a relative branch or a target.
    pub entry: &'static [u8],
    /// Offsets in `entry` of RIP-relative 32-bit displacements (each the
    /// last four bytes of its instruction).
    pub rip_relative: &'static [usize],
}

/// `xmem_pager_writeback_ranges_if_unaliased_q`: the load of window A's
/// base, RIP-relative.
pub const PLACE: Function = Function {
    name: "xmem_pager_writeback_ranges_if_unaliased_q",
    rva: 0x50F_75C0,
    entry: &[0x48, 0x8B, 0x05, 0xF9, 0x64, 0xD2, 0x04],
    rip_relative: &[3],
};
/// `xmem_stream_free_single_chunk_q`: the frame's allocation.
pub const RELEASE: Function = Function {
    name: "xmem_stream_free_single_chunk_q",
    rva: 0x4F8_EB60,
    entry: &[0x48, 0x81, 0xEC, 0x98, 0x00, 0x00, 0x00],
    rip_relative: &[],
};
/// `xmem_resource_map_release_q`: five pushes.
pub const RELEASE_MAP: Function = Function {
    name: "xmem_resource_map_release_q",
    rva: 0x4F8_EA40,
    entry: &[0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53],
    rip_relative: &[],
};
/// The pager's globals: window A's base, the windows' size, window B's base.
pub const WINDOW_A: usize = 0x9E1_DAC0;
pub const WINDOW_SIZE: usize = 0x9E1_DAC8;
pub const WINDOW_B: usize = 0x9E1_DAD0;

/// `gbuf_create_resource`: three pushes.
pub const CREATE: Function = Function {
    name: "gbuf_create_resource",
    rva: 0x006_DC20,
    entry: &[0x41, 0x57, 0x41, 0x56, 0x56],
    rip_relative: &[],
};
/// `tex_lock`: three pushes.
pub const LOCK: Function = Function {
    name: "tex_lock",
    rva: 0x512_1690,
    entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55],
    rip_relative: &[],
};
/// `tex_unlock`: the lock kept in r8, the load of its unmap resource.
pub const UNLOCK: Function = Function {
    name: "tex_unlock",
    rva: 0x4E8_ABE0,
    entry: &[0x49, 0x89, 0xC8, 0x48, 0x8B, 0x49, 0x10],
    rip_relative: &[],
};
/// `gbuf_release_parts`: a push and the frame's allocation.
pub const RELEASE_PARTS: Function = Function {
    name: "gbuf_release_parts",
    rva: 0x4FA_FE10,
    entry: &[0x56, 0x48, 0x83, 0xEC, 0x20],
    rip_relative: &[],
};
/// `gbuf_ring_lock_write`: not detoured (it jumps to [`LOCK`]); kept for
/// the table's check.
pub const RING_LOCK: Function = Function {
    name: "gbuf_ring_lock_write",
    rva: 0x512_1550,
    entry: &[0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20],
    rip_relative: &[],
};

/// The pager's windows as the title's globals hold them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Windows {
    pub cpu: usize,
    pub size: usize,
    pub gpu: usize,
}

/// A buffer object's header.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Resource {
    pub memory: usize,
    /// count x stride.
    pub len: usize,
    pub mem_flags: u16,
    pub bind: u16,
}

/// A lock record as it is now.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Lock {
    pub ptr: usize,
    pub size: usize,
    pub mode: u8,
    pub resource: Option<Resource>,
}

/// Where the title's statements go. Each runs on the title thread of the
/// call, inside the title's function: it must not wait on another title
/// thread.
#[derive(Clone, Copy)]
pub struct Events {
    /// A resource's physical chunks `(window-A address, bytes)` are placed.
    pub placed: fn(Windows, &[(usize, usize)]),
    /// A physical chunk goes back (`true`: inside a map's release).
    pub released: fn(Windows, usize, usize, bool),
    /// A buffer was created: (its header, the creation allocated its
    /// memory, initial data was copied in).
    pub created: fn(Resource, bool, bool),
    /// A lock was handed out (the title does not have its pointer yet).
    pub locked: fn(Lock),
    /// A lock is about to close.
    pub unlocking: fn(Lock),
    /// A buffer's memory `(memory, cpu_kind)` is about to go back.
    pub parts_released: fn(usize, u8),
}

static EVENTS: OnceLock<Events> = OnceLock::new();
static WINDOW_GLOBALS: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];
static ORIG_PLACE: AtomicUsize = AtomicUsize::new(0);
static ORIG_RELEASE: AtomicUsize = AtomicUsize::new(0);
static ORIG_RELEASE_MAP: AtomicUsize = AtomicUsize::new(0);
static ORIG_CREATE: AtomicUsize = AtomicUsize::new(0);
static ORIG_LOCK: AtomicUsize = AtomicUsize::new(0);
static ORIG_UNLOCK: AtomicUsize = AtomicUsize::new(0);
static ORIG_PARTS: AtomicUsize = AtomicUsize::new(0);

/// The pager's windows as the title's globals hold them now.
fn windows() -> Windows {
    let read = |i: usize| match WINDOW_GLOBALS[i].load(Ordering::Relaxed) {
        0 => 0,
        // SAFETY: an address in the title's mapped image, stored before any
        // detour could run.
        at => unsafe { (at as *const usize).read_volatile() },
    };
    Windows {
        cpu: read(0),
        size: read(1),
        gpu: read(2),
    }
}

/// The physical chunks of a resource map: `(destination, size)` of each.
///
/// # Safety
/// `map` is a resource map the title passed to one of its functions, alive
/// for the call.
pub unsafe fn physical_chunks(map: *const u8) -> Vec<(usize, usize)> {
    // SAFETY: by the contract, the header and the chunks it counts.
    unsafe {
        let (virtuals, physicals) = (usize::from(map.read()), usize::from(map.add(1).read()));
        (virtuals..virtuals + physicals)
            .map(|i| {
                let chunk = map.add(16 + 24 * i).cast::<u64>();
                (
                    chunk.add(1).read_unaligned() as usize,
                    chunk.add(2).read_unaligned() as usize,
                )
            })
            .collect()
    }
}

/// A buffer object's header.
///
/// # Safety
/// `resource` is a buffer object the title passed, alive for the call.
pub unsafe fn resource_at(resource: *const u8) -> Resource {
    // SAFETY: by the contract.
    unsafe {
        let count = resource.add(8).cast::<u32>().read_unaligned() as usize;
        let stride = (resource.add(0xC).cast::<u16>().read_unaligned() & 0xFFF) as usize;
        Resource {
            memory: resource.add(0x18).cast::<u64>().read_unaligned() as usize,
            len: count * stride,
            mem_flags: resource.add(0x10).cast::<u16>().read_unaligned(),
            bind: resource.add(0xE).cast::<u16>().read_unaligned(),
        }
    }
}

/// A lock record as it is now.
///
/// # Safety
/// `lock` is a lock the title passed, alive for the call; its resource, if
/// not null, too.
pub unsafe fn lock_at(lock: *const u8) -> Lock {
    // SAFETY: by the contract, the lock's 64 bytes and its resource.
    unsafe {
        let resource = lock.add(0x30).cast::<u64>().read_unaligned() as *const u8;
        Lock {
            ptr: lock.cast::<u64>().read_unaligned() as usize,
            size: lock.add(0x18).cast::<u32>().read_unaligned() as usize,
            mode: lock.add(0x3C).read(),
            resource: (!resource.is_null()).then(|| resource_at(resource)),
        }
    }
}

// ---- the detours ----------------------------------------------------------

extern "system" fn place_hook(map: *const u8) -> u64 {
    // SAFETY: the function as it was (one argument; `rax` passed back).
    let original: extern "system" fn(*const u8) -> u64 =
        unsafe { std::mem::transmute(ORIG_PLACE.load(Ordering::Acquire)) };
    let r = original(map);
    if let Some(ev) = EVENTS.get()
        && !map.is_null()
    {
        // SAFETY: the map the title passed, alive for this call.
        let chunks = unsafe { physical_chunks(map) };
        (ev.placed)(windows(), &chunks);
    }
    r
}

extern "system" fn release_hook(address: u64, size: u64, is_physical: u64) -> u64 {
    // SAFETY: as above, three arguments.
    let original: extern "system" fn(u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(ORIG_RELEASE.load(Ordering::Acquire)) };
    // A byte, in the low byte of its register.
    if is_physical & 0xff != 0
        && let Some(ev) = EVENTS.get()
    {
        (ev.released)(windows(), address as usize, size as usize, false);
    }
    original(address, size, is_physical)
}

extern "system" fn release_map_hook(manager: usize, map: *const u8) -> u64 {
    // SAFETY: as above, two arguments.
    let original: extern "system" fn(usize, *const u8) -> u64 =
        unsafe { std::mem::transmute(ORIG_RELEASE_MAP.load(Ordering::Acquire)) };
    if let Some(ev) = EVENTS.get()
        && !map.is_null()
    {
        // SAFETY: the map the title passed, alive for this call.
        let (whole, chunks) = unsafe {
            (
                map.add(2).cast::<u16>().read_unaligned() != 0,
                physical_chunks(map),
            )
        };
        let w = windows();
        for (address, size) in chunks {
            if address != 0 && (whole || size < 0x801) {
                (ev.released)(w, address, size, true);
            }
        }
    }
    original(manager, map)
}

extern "system" fn create_hook(buf: usize, init: usize) -> u64 {
    // SAFETY: as above, two arguments; `rax` passed back.
    let original: extern "system" fn(usize, usize) -> u64 =
        unsafe { std::mem::transmute(ORIG_CREATE.load(Ordering::Acquire)) };
    let (allocates, data) = if init == 0 {
        (true, false)
    } else {
        // SAFETY: the title's initial data record, alive for the call.
        unsafe {
            (
                ((init + 0x10) as *const u64).read_unaligned() == 0,
                (init as *const u64).read_unaligned() != 0,
            )
        }
    };
    let r = original(buf, init);
    if r & 0xff != 0
        && buf != 0
        && let Some(ev) = EVENTS.get()
    {
        // SAFETY: the buffer the title passed, alive for this call.
        let res = unsafe { resource_at(buf as *const u8) };
        (ev.created)(res, allocates, data);
    }
    r
}

extern "system" fn lock_hook(lock: *mut u8) -> u64 {
    // SAFETY: as above, one argument; `rax` passed back.
    let original: extern "system" fn(*mut u8) -> u64 =
        unsafe { std::mem::transmute(ORIG_LOCK.load(Ordering::Acquire)) };
    let r = original(lock);
    if r & 0xff != 0
        && !lock.is_null()
        && let Some(ev) = EVENTS.get()
    {
        // SAFETY: the lock the title passed, alive for this call.
        (ev.locked)(unsafe { lock_at(lock) });
    }
    r
}

extern "system" fn unlock_hook(lock: *mut u8) -> u64 {
    // SAFETY: as above, one argument; `rax` passed back.
    let original: extern "system" fn(*mut u8) -> u64 =
        unsafe { std::mem::transmute(ORIG_UNLOCK.load(Ordering::Acquire)) };
    if !lock.is_null()
        && let Some(ev) = EVENTS.get()
    {
        // SAFETY: the lock the title passed, alive for this call.
        (ev.unlocking)(unsafe { lock_at(lock) });
    }
    original(lock)
}

extern "system" fn parts_hook(parts: *const u8) -> u64 {
    // SAFETY: as above, one argument; `rax` passed back.
    let original: extern "system" fn(*const u8) -> u64 =
        unsafe { std::mem::transmute(ORIG_PARTS.load(Ordering::Acquire)) };
    if !parts.is_null()
        && let Some(ev) = EVENTS.get()
    {
        // SAFETY: the parts record the title passed, alive for this call.
        let (memory, cpu_kind) = unsafe {
            (
                parts.add(0x18).cast::<u64>().read_unaligned() as usize,
                parts.add(0x10).read(),
            )
        };
        (ev.parts_released)(memory, cpu_kind);
    }
    original(parts)
}

/// What [`install`] did, a line per function.
pub type Report = Vec<(&'static str, Result<(), String>)>;

/// Detours the pager's placement and releases (`streamed`) and the
/// write-combined heap's write windows, creations and releases (`wcheap`)
/// of the image of `size` bytes at `base`, telling `events`. The ends go in
/// first: a placement or an unlock heard without its end would leave a
/// range final after the title hands it out again, so a failure there
/// leaves the rest of that class unplaced. Another build than
/// [`BUILD_1_0_2_1`] is left alone.
///
/// # Safety
/// The image stays mapped and no thread runs its code yet.
#[cfg(windows)]
pub unsafe fn install(
    base: usize,
    size: usize,
    hash: &str,
    events: Events,
    streamed: bool,
    wcheap: bool,
) -> Report {
    let mut report: Report = Vec::new();
    if !hash.starts_with(BUILD_1_0_2_1) {
        report.push((
            "build",
            Err(format!(
                "not 1.0.2.1 ({BUILD_1_0_2_1}…): no title hooks, the generic guards"
            )),
        ));
        return report;
    }
    if EVENTS.set(events).is_err() {
        report.push(("events", Err("installed once already".into())));
        return report;
    }
    let mut place = |f: &Function, hook: usize, original: &AtomicUsize| -> bool {
        let r = if f.rva + f.entry.len() > size {
            Err("outside the image".to_string())
        } else {
            // SAFETY: the caller's promise; the bytes are compared first.
            unsafe { detour(base + f.rva, f.entry, f.rip_relative, hook, original) }
                .map_err(|e| e.to_string())
        };
        let ok = r.is_ok();
        report.push((f.name, r));
        ok
    };
    if streamed {
        for (slot, rva) in WINDOW_GLOBALS.iter().zip([WINDOW_A, WINDOW_SIZE, WINDOW_B]) {
            slot.store(base + rva, Ordering::Relaxed);
        }
        let _ = place(&RELEASE, release_hook as *const () as usize, &ORIG_RELEASE)
            && place(
                &RELEASE_MAP,
                release_map_hook as *const () as usize,
                &ORIG_RELEASE_MAP,
            )
            && place(&PLACE, place_hook as *const () as usize, &ORIG_PLACE);
    }
    if wcheap {
        let _ = place(
            &RELEASE_PARTS,
            parts_hook as *const () as usize,
            &ORIG_PARTS,
        ) && place(&UNLOCK, unlock_hook as *const () as usize, &ORIG_UNLOCK)
            && place(&LOCK, lock_hook as *const () as usize, &ORIG_LOCK)
            && place(&CREATE, create_hook as *const () as usize, &ORIG_CREATE);
    }
    report
}

// ---- the detour (LARP `crates/larp-loader/src/detour.rs`) -------------------
//
// function:  jmp relay              ; E9 rel32, over its first instructions
// relay:     jmp [rip+0]; <hook>    ; FF 25 00000000, imm64
// original:  <the instructions the jump displaced>
//            jmp [rip+0]; <function + their length>

/// `jmp [rip+0]`, followed by the address.
const JUMP: [u8; 6] = [0xFF, 0x25, 0, 0, 0, 0];
const JUMP_LEN: usize = JUMP.len() + 8;
const MAX_DISPLACED: usize = 19;
const SLOT: usize = (JUMP_LEN + MAX_DISPLACED + JUMP_LEN).next_multiple_of(16);
const CODE_PAGE: usize = 0x1000;
/// A page of ours serves functions this close (a rel32 reaches 2 GiB; the
/// rest is for what displaced RIP-relative operands address).
const REACH: usize = 0x6000_0000;

static PAGES: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

/// A fresh committed read-write page of ours within 1 GiB of `near`.
#[cfg(windows)]
pub(crate) fn near_page(near: usize) -> Option<usize> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_FREE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualAlloc,
        VirtualQuery,
    };
    const GRAN: usize = 0x1_0000;
    const SPAN: usize = 0x4000_0000;
    let start = near & !(GRAN - 1);
    let lo = start.saturating_sub(SPAN).max(GRAN * 16);
    let hi = start.saturating_add(SPAN);
    let try_at = |at: usize| -> Option<usize> {
        // SAFETY: a plain-old-data out parameter.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a query of our own address space.
        let n = unsafe {
            VirtualQuery(
                at as *const _,
                &mut info,
                std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if n == 0 || info.State != MEM_FREE {
            return None;
        }
        // SAFETY: a free range of our address space.
        let p = unsafe {
            VirtualAlloc(
                at as *const _,
                CODE_PAGE,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        (!p.is_null()).then_some(p as usize)
    };
    // Below first (nothing of the title's grows down into it), then above.
    let mut at = start;
    while at >= lo + GRAN {
        at -= GRAN;
        if let Some(p) = try_at(at) {
            return Some(p);
        }
    }
    let mut at = start;
    while at + GRAN < hi {
        at += GRAN;
        if let Some(p) = try_at(at) {
            return Some(p);
        }
    }
    None
}

/// Puts `hook` in place of the function at `target`, whose first bytes are
/// `displaced` (whole instructions, 5 to 19 bytes, no relative branch and
/// no branch target among them; RIP-relative displacements at
/// `rip_relative`), and stores in `original` what to call for the function
/// as it was, before the first call can reach the hook. On an error the
/// function is as it was.
///
/// # Safety
/// `target` is mapped code that no thread runs yet; `hook` has the
/// function's signature and lives as long as the process.
#[cfg(windows)]
pub unsafe fn detour(
    target: usize,
    displaced: &[u8],
    rip_relative: &[usize],
    hook: usize,
    original: &AtomicUsize,
) -> Result<(), String> {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{
        PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, VirtualProtect,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let len = displaced.len();
    if !(5..=MAX_DISPLACED).contains(&len) {
        return Err(format!(
            "a detour displaces 5 to {MAX_DISPLACED} bytes, not {len}"
        ));
    }
    if let Some(&at) = rip_relative.iter().find(|&&at| at + 4 > len) {
        return Err(format!(
            "a displacement at {at} is not inside the displaced bytes"
        ));
    }
    // SAFETY: mapped code, by contract.
    let found = unsafe { std::slice::from_raw_parts(target as *const u8, len) };
    if found != displaced {
        return Err(format!(
            "the code at {target:#x} is {found:02x?}, not the code the hook was written for"
        ));
    }
    let mut pages = PAGES.lock().unwrap_or_else(|e| e.into_inner());
    let serves =
        |&(page, used): &(usize, usize)| page.abs_diff(target) <= REACH && used + SLOT <= CODE_PAGE;
    let index = match pages.iter().position(serves) {
        Some(i) => i,
        None => {
            let page = near_page(target).ok_or_else(|| format!("no free page near {target:#x}"))?;
            pages.push((page, 0));
            pages.len() - 1
        }
    };
    let (page, used) = pages[index];
    let relay = page + used;
    let copy = relay + JUMP_LEN;
    let mut code = Vec::with_capacity(SLOT);
    code.extend_from_slice(&JUMP);
    code.extend_from_slice(&(hook as u64).to_le_bytes());
    code.extend_from_slice(displaced);
    for &at in rip_relative {
        // The operand is where it was; the instruction is not.
        let field = JUMP_LEN + at;
        let old = i32::from_le_bytes(code[field..field + 4].try_into().expect("four bytes"));
        let aimed = (target + at + 4).wrapping_add_signed(old as isize);
        let new = i32::try_from(aimed as i64 - (copy + at + 4) as i64)
            .map_err(|_| format!("{aimed:#x} is out of reach of a 32-bit displacement"))?;
        code[field..field + 4].copy_from_slice(&new.to_le_bytes());
    }
    code.extend_from_slice(&JUMP);
    code.extend_from_slice(&((target + len) as u64).to_le_bytes());
    let jump = i32::try_from(relay as i64 - (target + 5) as i64)
        .map_err(|_| format!("{relay:#x} is out of reach of a 32-bit jump"))?;
    // SAFETY: our page (other slots of it may be running: it stays
    // executable), then the function's first bytes, by contract, made
    // writable for the jump and given their protection back.
    unsafe {
        let mut target_old = 0u32;
        if VirtualProtect(
            target as *const _,
            len,
            PAGE_EXECUTE_READWRITE,
            &mut target_old,
        ) == 0
        {
            return Err(format!("the code at {target:#x} cannot be made writable"));
        }
        let mut page_old = 0u32;
        if VirtualProtect(
            page as *const _,
            CODE_PAGE,
            PAGE_EXECUTE_READWRITE,
            &mut page_old,
        ) == 0
        {
            VirtualProtect(target as *const _, len, target_old, &mut target_old);
            return Err(format!("our page at {page:#x} cannot be made writable"));
        }
        std::ptr::copy_nonoverlapping(code.as_ptr(), relay as *mut u8, code.len());
        VirtualProtect(
            page as *const _,
            CODE_PAGE,
            PAGE_EXECUTE_READ,
            &mut page_old,
        );
        FlushInstructionCache(GetCurrentProcess(), relay as *const _, code.len());
        pages[index].1 = used + SLOT;
        original.store(copy, Ordering::Release);
        let entry = std::slice::from_raw_parts_mut(target as *mut u8, len);
        entry[0] = 0xE9;
        entry[1..5].copy_from_slice(&jump.to_le_bytes());
        entry[5..].fill(0xCC);
        VirtualProtect(target as *const _, len, target_old, &mut target_old);
        FlushInstructionCache(GetCurrentProcess(), target as *const _, len);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [Function; 8] = [
        PLACE,
        RELEASE,
        RELEASE_MAP,
        CREATE,
        LOCK,
        UNLOCK,
        RELEASE_PARTS,
        RING_LOCK,
    ];

    #[test]
    fn the_table_is_whole_instructions_with_room_for_a_jump() {
        for f in ALL {
            assert!(
                (5..=MAX_DISPLACED).contains(&f.entry.len()),
                "{}: {} bytes",
                f.name,
                f.entry.len()
            );
            for &at in f.rip_relative {
                assert!(at + 4 <= f.entry.len(), "{}", f.name);
            }
        }
        let mut rvas: Vec<usize> = ALL.iter().map(|f| f.rva).collect();
        rvas.sort_unstable();
        rvas.dedup();
        assert_eq!(rvas.len(), ALL.len(), "one function each");
        // The placement's first load is window A's base (as LARP's table
        // says: `mov rax, [rip+d]` at +0x50f75c0 reads +0x9e1dac0).
        let d = i32::from_le_bytes(PLACE.entry[3..7].try_into().unwrap());
        assert_eq!(
            (PLACE.rva + PLACE.entry.len()).wrapping_add_signed(d as isize),
            WINDOW_A
        );
        assert_eq!((WINDOW_SIZE - WINDOW_A, WINDOW_B - WINDOW_A), (8, 0x10));
    }

    #[test]
    fn a_map_names_its_physical_chunks_after_its_virtual_ones() {
        let mut map = vec![0u8; 16 + 24 * 4];
        map[0] = 1; // one virtual chunk
        map[1] = 3; // three physical
        let put = |m: &mut Vec<u8>, i: usize, src: u64, dst: u64, size: u64| {
            let at = 16 + 24 * i;
            m[at..at + 8].copy_from_slice(&src.to_le_bytes());
            m[at + 8..at + 16].copy_from_slice(&dst.to_le_bytes());
            m[at + 16..at + 24].copy_from_slice(&size.to_le_bytes());
        };
        put(&mut map, 0, 1, 0x1111, 0x10);
        put(&mut map, 1, 2, 0x4_0000_0000, 0x1_0000);
        put(&mut map, 2, 3, 0x4_0001_0000, 0x800);
        put(&mut map, 3, 4, 0x4_0002_0000, 0x2_0000);
        // SAFETY: our buffer, laid out as a map.
        let chunks = unsafe { physical_chunks(map.as_ptr()) };
        assert_eq!(
            chunks,
            vec![
                (0x4_0000_0000, 0x1_0000),
                (0x4_0001_0000, 0x800),
                (0x4_0002_0000, 0x2_0000)
            ]
        );
    }

    #[test]
    fn a_lock_and_its_buffer_are_read_as_the_title_lays_them_out() {
        let mut buf = [0u8; 0x40];
        buf[8..12].copy_from_slice(&100u32.to_le_bytes());
        buf[0xC..0xE].copy_from_slice(&(0xF000u16 | 64).to_le_bytes());
        buf[0xE..0x10].copy_from_slice(&0x88u16.to_le_bytes());
        buf[0x10..0x12].copy_from_slice(&0x5u16.to_le_bytes());
        buf[0x18..0x20].copy_from_slice(&0x1_5000_0000u64.to_le_bytes());
        let mut lock = [0u8; 0x40];
        lock[0..8].copy_from_slice(&0x1_5000_0100u64.to_le_bytes());
        lock[0x18..0x1C].copy_from_slice(&0x400u32.to_le_bytes());
        lock[0x30..0x38].copy_from_slice(&(buf.as_ptr() as u64).to_le_bytes());
        lock[0x3C] = 2;
        // SAFETY: our buffers, laid out as the title's.
        let l = unsafe { lock_at(lock.as_ptr()) };
        assert_eq!(
            l,
            Lock {
                ptr: 0x1_5000_0100,
                size: 0x400,
                mode: 2,
                resource: Some(Resource {
                    memory: 0x1_5000_0000,
                    len: 6400,
                    mem_flags: 5,
                    bind: 0x88,
                }),
            }
        );
        lock[0x30..0x38].fill(0);
        // SAFETY: as above.
        assert_eq!(unsafe { lock_at(lock.as_ptr()) }.resource, None);
    }

    static ORIG_TEST: AtomicUsize = AtomicUsize::new(0);

    extern "system" fn test_hook(x: u64) -> u64 {
        // SAFETY: the detoured function as it was, one argument.
        let original: extern "system" fn(u64) -> u64 =
            unsafe { std::mem::transmute(ORIG_TEST.load(Ordering::Acquire)) };
        original(x) + 1000
    }

    /// A function of ours whose first instruction is RIP-relative (as the
    /// placement's is): detoured, its moved load still reads its data.
    #[cfg(windows)]
    #[test]
    fn a_detour_moves_a_rip_relative_load_and_keeps_the_function_callable() {
        use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READ, VirtualProtect};
        let page = near_page(test_hook as *const () as usize).expect("a page");
        // mov rax, [rip + (0x100 - 7)] ; add rax, rcx ; ret ; data 42 at +0x100
        let mut code = vec![0x48, 0x8B, 0x05];
        code.extend((0x100i32 - 7).to_le_bytes());
        code.extend([0x48, 0x01, 0xC8, 0xC3]);
        // SAFETY: our fresh page.
        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), page as *mut u8, code.len());
            ((page + 0x100) as *mut u64).write(42);
            let mut old = 0;
            VirtualProtect(page as *const _, 0x1000, PAGE_EXECUTE_READ, &mut old);
        }
        // SAFETY: our executable page holding a one-argument routine.
        let f: extern "system" fn(u64) -> u64 = unsafe { std::mem::transmute(page) };
        assert_eq!(f(5), 47);
        // Other bytes: refused, nothing changed.
        // SAFETY: our page, nothing runs it now.
        assert!(
            unsafe {
                detour(
                    page,
                    &[0x48, 0x8B, 0x05, 0, 0, 0, 0],
                    &[3],
                    test_hook as *const () as usize,
                    &ORIG_TEST,
                )
            }
            .is_err()
        );
        assert_eq!(f(5), 47);
        // SAFETY: as above.
        unsafe {
            detour(
                page,
                &code[..7],
                &[3],
                test_hook as *const () as usize,
                &ORIG_TEST,
            )
        }
        .unwrap();
        assert_eq!(f(5), 1047);
        assert_eq!(f(8), 1050);
    }
}
