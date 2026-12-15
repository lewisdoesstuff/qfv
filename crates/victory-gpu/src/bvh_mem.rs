//! The title's ray-tracing structure memory, followed (Wave H16b): what the
//! title hands out and gives back is told to `vkrt`, so a host structure
//! lives exactly as long as the title memory its console address names.
//!
//! Ported from ka1qux/clancy-larp (GPL-3.0), commit 0d66ded: the detours are
//! `apps/clancy/src/hooks.rs` (`bvh_memory`, `bvh_alloc`, `bvh_freed`), the
//! sites `crates/clancy-game/src/hooks.rs` (`bvh_alloc`, `bvh_free`,
//! `bvh_arena` of 1.0.2.1), the arena's entries `crates/clancy-gpu/src/bvh.rs`
//! (`handed_out`, `in_arena`) and the free's cases `crates/clancy-gpu/src/rt.rs`
//! (`freed`). Clancy's host buffers in place of the title's memory are not
//! ported: here the title's memory stays the title's, and only the lifetime is
//! read from it.
//!
//! **The sites** (game_scarlett_master.exe 1.0.2.1, BLAKE3 `b99f876b…`; the
//! bytes below checked against the image, 12-15):
//! - +0xbfafb0 `xmem_free_bvh(memory)`: `push rsi; sub rsp, 20h; test rcx,
//!   rcx; je ...; mov rsi, rcx; mov rcx, [rip+0x7825844]` (= +0x8420808,
//!   `g_mem_bvh_arena_q`); `call [rax+0C0h]` (the arena's owns entry); then a
//!   jump to the arena's free or to the write-combined heap's. Every caller
//!   delays it past the card's last use of the memory.
//! - +0x56abf90 `xmem_alloc_wc_256_or_break(size)`: `sub rsp, 28h; mov dl, 1;
//!   call xmem_alloc_bvh_q; test rax, rax; je int3`: the blocks of structure
//!   memory (the arena's block, each top level's, the cube's, the quad's).
//! - +0x8420808 `g_mem_bvh_arena_q` (in `.data`): the structure arena, an
//!   allocator whose vtable +0x48 `(this, address)` gives the size of the
//!   range it handed out there (0 for one it did not), and +0xC0 `(this,
//!   address)` whether the address lies in its block. Both take a lock of the
//!   title's: called with no lock of ours held.
//!
//! **What is followed**:
//! - [`span_at`]: at a title BLAS build (on the title's thread, before the
//!   build is recorded), the size of the arena range that starts at its
//!   destination: the exact console bytes the structure owns
//!   (`VICTORY_VK_RT_RANGE_EVICT`, `vkrt` `stale_overlaps`).
//! - The free (`VICTORY_VK_RT_FREE_HOOK`): before the title's own free runs,
//!   the freed range is the arena's size for an arena range, the block's size
//!   for a block of ours (recorded by the alloc detour), else the freed address
//!   alone; every host structure keyed in it is evicted
//!   (`vkrt::title_bvh_freed`, retired after the submissions in flight).

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

/// The free hook's switch (on unless `=0` / `off`; read at start).
const FREE_HOOK: &str = "VICTORY_VK_RT_FREE_HOOK";
/// The range eviction's switch (on unless `=0` / `off`; read at start).
const RANGE_EVICT: &str = "VICTORY_VK_RT_RANGE_EVICT";

/// The build the sites are for (its BLAKE3, hexadecimal).
pub const BUILD_1_0_2_1: &str = crate::fence_wait::BUILD_1_0_2_1;

/// A title function to detour.
#[derive(Debug, Clone, Copy)]
pub struct Function {
    /// Its offset in the image.
    pub rva: usize,
    /// Its first whole instructions (what the detour's jump displaces).
    pub entry: &'static [u8],
}

/// The title's structure memory functions and its arena global, by image
/// offset.
#[derive(Debug, Clone, Copy)]
pub struct Site {
    /// `xmem_alloc_wc_256_or_break(size) -> address`.
    pub alloc: Function,
    /// `xmem_free_bvh(memory)`.
    pub free: Function,
    /// `g_mem_bvh_arena_q`.
    pub arena: usize,
}

/// 1.0.2.1's (clancy-larp's table).
pub const SITE_1_0_2_1: Site = Site {
    // sub rsp, 28h; mov dl, 1.
    alloc: Function {
        rva: 0x56a_bf90,
        entry: &[0x48, 0x83, 0xEC, 0x28, 0xB2, 0x01],
    },
    // push rsi; sub rsp, 20h.
    free: Function {
        rva: 0xbf_afb0,
        entry: &[0x56, 0x48, 0x83, 0xEC, 0x20],
    },
    arena: 0x842_0808,
};

/// The site for the build of that hash, if there is one.
pub fn site(blake3_hex: &str) -> Option<Site> {
    blake3_hex
        .eq_ignore_ascii_case(BUILD_1_0_2_1)
        .then_some(SITE_1_0_2_1)
}

/// A switch at start: on unless `0` / `off`.
fn on_at_start(name: &str) -> bool {
    std::env::var_os(name).is_none_or(|v| {
        let v = v.to_string_lossy();
        let v = v.trim();
        v != "0" && !v.eq_ignore_ascii_case("off")
    })
}

/// The image the arena's entries must lie in: `[base, base + size)`.
static IMAGE: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
/// `g_mem_bvh_arena_q`'s address (0: not known, or the switches are off).
static ARENA: AtomicUsize = AtomicUsize::new(0);
/// [`span_at`] answers (`VICTORY_VK_RT_RANGE_EVICT` on and the arena known).
static SPANS_ON: AtomicBool = AtomicBool::new(false);
/// The free detour tells `vkrt` (in place).
static FREE_ON: AtomicBool = AtomicBool::new(false);

/// The functions as they were (the detours' copies of their entries).
static ALLOC_ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static FREE_ORIGINAL: AtomicUsize = AtomicUsize::new(0);

/// Blocks of structure memory alive (`xmem_alloc_wc_256_or_break`): address
/// to size.
static BLOCKS: Mutex<BTreeMap<u64, u64>> = Mutex::new(BTreeMap::new());

/// Frees seen: of an arena range, of a block, of anything else; blocks
/// allocated.
static FREED_ARENA: AtomicU64 = AtomicU64::new(0);
static FREED_BLOCK: AtomicU64 = AtomicU64::new(0);
static FREED_OTHER: AtomicU64 = AtomicU64::new(0);
static BLOCKS_MADE: AtomicU64 = AtomicU64::new(0);

/// `[arena frees, block frees, other frees, blocks made]` since the start.
pub fn counters() -> [u64; 4] {
    [
        FREED_ARENA.load(Ordering::Relaxed),
        FREED_BLOCK.load(Ordering::Relaxed),
        FREED_OTHER.load(Ordering::Relaxed),
        BLOCKS_MADE.load(Ordering::Relaxed),
    ]
}

/// Whether the free hook is in place.
pub fn free_hooked() -> bool {
    FREE_ON.load(Ordering::Relaxed)
}

/// Follows the title's structure memory in the image at `base` of `size`
/// bytes, if `blake3_hex` is the build the sites are for and hardware RT is
/// requested: the arena global for [`span_at`] (`VICTORY_VK_RT_RANGE_EVICT`)
/// and the two detours (`VICTORY_VK_RT_FREE_HOOK`); `detour` places one
/// (victory-loader's, which compares `entry` with the code first and leaves
/// another build's alone). Call before the title runs.
pub fn install(
    blake3_hex: &str,
    base: usize,
    size: usize,
    detour: impl Fn(usize, &[u8], &[usize], usize, &'static AtomicUsize) -> Result<(), String>,
) {
    if !crate::vkrt::requested() {
        return;
    }
    let (spans, free) = (on_at_start(RANGE_EVICT), on_at_start(FREE_HOOK));
    if !spans && !free {
        tracing::info!("vk RT memory: not followed ({RANGE_EVICT}=0, {FREE_HOOK}=0)");
        return;
    }
    let Some(site) = site(blake3_hex) else {
        tracing::info!("vk RT memory: no site for this build, not followed");
        return;
    };
    let inside = |rva: usize, len: usize| rva.checked_add(len).is_some_and(|end| end <= size);
    if !inside(site.alloc.rva, site.alloc.entry.len())
        || !inside(site.free.rva, site.free.entry.len())
        || !inside(site.arena, 8)
    {
        tracing::warn!("vk RT memory: a site lies outside the image, not followed");
        return;
    }
    IMAGE[0].store(base, Ordering::Relaxed);
    IMAGE[1].store(size, Ordering::Relaxed);
    ARENA.store(base + site.arena, Ordering::Release);
    SPANS_ON.store(spans, Ordering::Release);
    if spans {
        tracing::info!(
            "vk RT memory: a BLAS build names the arena range at its address ({RANGE_EVICT}; from clancy-larp)"
        );
    }
    if !free {
        tracing::info!("vk RT memory: the title's frees not followed ({FREE_HOOK}=0)");
        return;
    }
    // The alloc first: a block recorded is only of use to the free. Without
    // it a block's free evicts its address alone.
    match detour(
        base + site.alloc.rva,
        site.alloc.entry,
        &[],
        bvh_alloc_detour as *const () as usize,
        &ALLOC_ORIGINAL,
    ) {
        Ok(()) => tracing::info!(
            "vk RT memory: xmem_alloc_wc_256_or_break at +{:#x} recorded",
            site.alloc.rva
        ),
        Err(error) => tracing::warn!(
            %error,
            "vk RT memory: xmem_alloc_wc_256_or_break not detoured; a block's free evicts its address alone"
        ),
    }
    match detour(
        base + site.free.rva,
        site.free.entry,
        &[],
        bvh_free_detour as *const () as usize,
        &FREE_ORIGINAL,
    ) {
        Ok(()) => {
            FREE_ON.store(true, Ordering::Release);
            tracing::info!(
                "vk RT memory: xmem_free_bvh at +{:#x} evicts the structures in what it frees ({FREE_HOOK}; from clancy-larp)",
                site.free.rva
            );
        }
        Err(error) => {
            tracing::warn!(%error, "vk RT memory: xmem_free_bvh not detoured; frees not followed");
        }
    }
}

// ---- the arena's entries -----------------------------------------------------

/// Whether `at` is code of the image (the arena's vtable entries must be).
fn in_image(at: usize) -> bool {
    let (base, size) = (
        IMAGE[0].load(Ordering::Relaxed),
        IMAGE[1].load(Ordering::Relaxed),
    );
    base != 0 && at >= base && at - base < size
}

/// The arena object and its vtable entry at `slot`; `None` without one (not
/// known for this build, none made yet, or after the device's end), or when
/// the vtable or the entry is not in the image.
fn arena_entry(slot: usize) -> Option<(usize, usize)> {
    let global = ARENA.load(Ordering::Acquire);
    if global == 0 {
        return None;
    }
    // SAFETY: the global is 8 bytes of the image's `.data` (checked in
    // `install`), written only by the title.
    let arena = unsafe { (global as *const usize).read_volatile() };
    if arena == 0 || !arena.is_multiple_of(8) {
        return None;
    }
    // SAFETY: a non-null arena object of the title's: its first word is its
    // vtable, as `xmem_free_bvh` reads it.
    let vtable = unsafe { (arena as *const usize).read_volatile() };
    if !in_image(vtable) || !vtable.is_multiple_of(8) {
        return None;
    }
    // SAFETY: a vtable in the image, read as the title reads it.
    let entry = unsafe { ((vtable + slot) as *const usize).read_volatile() };
    in_image(entry).then_some((arena, entry))
}

/// Whether `at` lies in the arena's block (+0xC0, what `xmem_free_bvh`
/// asks). A title lock: call with no lock of ours held.
fn in_arena(at: u64) -> bool {
    let Some((arena, entry)) = arena_entry(0xC0) else {
        return false;
    };
    // SAFETY: the title's allocator's owns entry, called as `xmem_free_bvh`
    // calls it.
    let owns: extern "system" fn(usize, u64) -> u8 = unsafe { std::mem::transmute(entry) };
    owns(arena, at) != 0
}

/// The size of the range the arena handed out at `at` (+0x48), 0 for an
/// address it did not hand out. A title lock: call with no lock of ours held.
fn handed_out(at: u64) -> u64 {
    let Some((arena, entry)) = arena_entry(0x48) else {
        return 0;
    };
    // SAFETY: the title's allocator's size entry, called as the title calls it.
    let size: extern "system" fn(usize, u64) -> u64 = unsafe { std::mem::transmute(entry) };
    size(arena, at)
}

/// The arena range a title structure at `at` owns: its size when the arena
/// handed out a range that starts at `at`, else 0 (not in the arena, inside
/// a range, the arena not known, `VICTORY_VK_RT_RANGE_EVICT=0`). Called on
/// the title's thread at its build call, with no lock of ours held.
pub fn span_at(at: u64) -> u64 {
    if at == 0 || !SPANS_ON.load(Ordering::Relaxed) || !in_arena(at) {
        return 0;
    }
    plausible(handed_out(at))
}

/// A range size the arena gave, kept when it is one a structure can have
/// (on 256 bytes, under 4 GiB), else 0.
fn plausible(n: u64) -> u64 {
    if n != 0 && n.is_multiple_of(256) && n < (1 << 32) {
        n
    } else {
        0
    }
}

// ---- the detours -------------------------------------------------------------

/// What a free of `at` gives back: an arena range (its size), a block of
/// ours (its size), or anything else (the address alone: 1). Before the
/// title's own free runs (after it the arena's size entry says 0).
fn freed_span(at: u64) -> u64 {
    if in_arena(at) {
        let n = plausible(handed_out(at));
        if n != 0 {
            FREED_ARENA.fetch_add(1, Ordering::Relaxed);
            return n;
        }
    }
    // The arena's block shares its address with the first range: the size
    // entry tells them apart (0 for the base when nothing is handed out
    // there, as when the block itself goes).
    let block = BLOCKS.lock().unwrap_or_else(|e| e.into_inner()).remove(&at);
    match block {
        Some(len) if len != 0 => {
            FREED_BLOCK.fetch_add(1, Ordering::Relaxed);
            len
        }
        _ => {
            FREED_OTHER.fetch_add(1, Ordering::Relaxed);
            1
        }
    }
}

/// In place of `xmem_alloc_wc_256_or_break(size)`: the function as it was;
/// the block it made is recorded.
extern "system" fn bvh_alloc_detour(size: u64) -> u64 {
    // SAFETY: the detour saved the original, with this signature, before
    // the title could call it.
    let original: extern "system" fn(u64) -> u64 =
        unsafe { std::mem::transmute(ALLOC_ORIGINAL.load(Ordering::Acquire)) };
    let at = original(size);
    if at != 0 && size != 0 {
        BLOCKS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(at, size);
        BLOCKS_MADE.fetch_add(1, Ordering::Relaxed);
    }
    at
}

/// In place of `xmem_free_bvh(memory)`: the structures in what it frees are
/// evicted, then the function as it was gives the memory back. Its `rax` is
/// passed back (the function returns nothing its callers read).
extern "system" fn bvh_free_detour(memory: u64) -> u64 {
    if memory != 0 {
        let span = freed_span(memory);
        crate::vkrt::title_bvh_freed(memory, span);
    }
    // SAFETY: the detour saved the original, with this signature, before
    // the title could call it.
    let original: extern "system" fn(u64) -> u64 =
        unsafe { std::mem::transmute(FREE_ORIGINAL.load(Ordering::Acquire)) };
    original(memory)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_1_0_2_1_sites_are_the_checked_bytes() {
        let s = site(BUILD_1_0_2_1).expect("1.0.2.1 has a site");
        assert_eq!(s.free.rva, 0xbf_afb0);
        assert_eq!(s.free.entry, &[0x56, 0x48, 0x83, 0xEC, 0x20]);
        assert_eq!(s.alloc.rva, 0x56a_bf90);
        assert_eq!(s.alloc.entry, &[0x48, 0x83, 0xEC, 0x28, 0xB2, 0x01]);
        assert_eq!(s.arena, 0x842_0808);
        // The loader's detour displaces 5 to 19 bytes.
        for f in [s.free, s.alloc] {
            assert!((5..=19).contains(&f.entry.len()));
        }
        // xmem_free_bvh's `mov rcx, [rip+0x7825844]` ends at +0xbfafc4.
        assert_eq!(0xbf_afc4 + 0x782_5844, s.arena);
        assert!(site(&"0".repeat(64)).is_none());
        assert!(site(&BUILD_1_0_2_1.to_ascii_uppercase()).is_some());
    }

    #[test]
    fn only_structure_sized_ranges_are_kept() {
        assert_eq!(plausible(0), 0);
        assert_eq!(plausible(255), 0);
        assert_eq!(plausible(257), 0);
        assert_eq!(plausible(256), 256);
        assert_eq!(plausible(64 << 20), 64 << 20);
        assert_eq!(plausible(1 << 32), 0);
    }

    #[test]
    fn without_an_arena_no_span_is_given() {
        // Nothing installed in a test: the arena is unknown.
        assert_eq!(span_at(0x1000), 0);
        assert!(arena_entry(0x48).is_none());
    }
}
