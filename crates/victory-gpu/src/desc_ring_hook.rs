//! The title's two dynamic descriptor-table builders hooked, so the
//! descriptor sync can learn the written pages of the 0x8404 ring's overlap
//! with the shader-visible view heap without `GetWriteWatch`
//! (`VICTORY_VK_DESC_RING_NO_WW`, on unless `=0`;
//! `VICTORY_VK_DESC_RING_HOOK_VERIFY`, off; Track 2a part B, 12-15).
//!
//! **Why.** The overlap (27 MiB, ~6,900 pages) is asked about with
//! `GetWriteWatch` at every descriptor take (the submit thread's own take
//! and the `vk-heap-sync` poll): ~600-820 ms of kernel time a 10 s, and the
//! reset walks every page of it each time.
//!
//! **The sites** (game_scarlett_master.exe 1.0.2.1, BLAKE3 `b99f876b…`;
//! disassembled with Capstone 5.0.7 on 12-15). Under vk `Device.out_of_line`
//! routes every inlinable descriptor copy / CBV / placed view of the title
//! through our device methods (`Create*View`, `CopyDescriptors*`); the only
//! inline 32-byte stores into the ring overlap are these two table builders:
//! - **Builder 1** +0x4d9efd0 (`.pdata [0x4d9efd0, 0x4d9f1f0)`), reached only
//!   through its thunk +0x4d9efc0 (`add rcx, 12780h; jmp`), called from
//!   +0x321d3 and +0x248c413; stores at +0x4d9f059, +0x4d9f117, +0x4d9f1a8.
//! - **Builder 2** +0x4eec8e0 (`.pdata [0x4eec8e0, 0x4eecb15)`), reached only
//!   through its thunk +0x4eec8d0 (`add rcx, 12300h; jmp`), called from
//!   +0x248c7d3; stores at +0x4eec968, +0x4eeca12, +0x4eeca8d.
//!
//! No other rel32 call or jump reaches either thunk or body, and the image
//! holds no 64-bit pointer to them (only their `.pdata` entries). Both start
//! with the same 16 bytes ([`PROLOGUE`]: eight callee-saved pushes and
//! `sub rsp, 28h`; no RIP-relative operand, no branch), which the detour
//! displaces whole. Both are `void (rcx ctx, rdx record, r8 table)`, plain
//! Win64: the callers use nothing but callee-saved registers after the call.
//! Builder 1 keeps `rdx` / `r8` in `rdi` / `rsi`, builder 2 uses `rdx` /
//! `r8` in place (saving and restoring them around its inner calls); neither
//! moves the table or allocates one (the caller allocated it: `+0x2484aa0` /
//! `+0x248ca60`, `word [record+8] * [descriptor size]` bytes from the page
//! pool's bump). The record: section counts (bytes) at +0xb, +0xd and +0xf,
//! their packed `u32` entries back to back from +0x18; entry `e` copies 32
//! bytes to `table + ((e >> 11) & 0x7fe0)` (slot `(e >> 16) & 0x3ff`). The
//! inner calls (+0x4d9f1f0 / +0x4d9f500, +0x4eecb20 / +0x4eecb30) refresh a
//! cached source descriptor: a constant upload in the pool and a placed view
//! made through our device method 0x230; nothing of the table.
//!
//! **What is recorded.** After the original returns (every store of it done),
//! the pages of the record's entries are set in a bitset of the placed view
//! heap's 4 KiB pages ([`Region`]; ~38 MiB is ~9,700 bits), one
//! `fetch_or(Release)` per word touched (one for nearly every table). Our
//! own stores into the heap (`store_record`, `copy_simple`: every
//! `Create*View` and `CopyDescriptors*`) mark their pages the same way. The
//! descriptor take drains the bits of the range it asks about with
//! `fetch_and(AcqRel)`: a bit seen means the bytes it stands for are seen; a
//! bit set after the drain waits for the next one.
//!
//! **Modes.** The hooks go in when either switch is on (also when
//! `VICTORY_VK_DESC_RING_NO_WW` is one of `VICTORY_AB`'s), so by default, on
//! the 1.0.2.1 build only, after both builders' thunks and bodies and the
//! three calls are compared byte for byte with the image. With both off
//! nothing is put in and nothing changes.
//! - `VICTORY_VK_DESC_RING_HOOK_VERIFY=1` (diagnostic): the take still asks
//!   `GetWriteWatch` and syncs what it says, as before. The hooks' pages for
//!   the same range are compared with it at every take: `hook_pages`,
//!   `ww_pages`, and with one take of slack for a builder still running
//!   across a drain, `missed_by_hook` (written by the kernel's word, named by
//!   no hook this take or the next) and `extra_by_hook` (named by a hook,
//!   not written by the kernel's word this take or the next). A page the
//!   hooks have not named is synced as `vram_home::DESC_MISS`, so the sync
//!   counts the records on it that really changed (`missed_changed`). The
//!   first 16 missed pages are logged with their first nonzero slot. The
//!   static prefix of the heap (outside the ring, under the memory engine's
//!   CPU watch) is compared the same way (`static:`).
//! - `VICTORY_VK_DESC_RING_NO_WW` (on unless `=0`; A/B-flippable): the ring
//!   overlap's written pages come from the bitset alone; `GetWriteWatch` is
//!   not asked about the overlap by the descriptor sync. Refused (as before)
//!   unless both builders are in, the heap is the one the bitset covers, and
//!   the descriptor feed (`VICTORY_VK_DESC_FEED*`) is off. Only after a VERIFY
//!   run shows `missed_changed=0`.
//!
//! **Builder 1 is ours** ([`native`], `VICTORY_DESC_RING_NATIVE`, on unless
//! `=0`): with its hook in, one walk of the record fills the table, uploads its
//! constants and marks the pages, and the title's own code does not run.
//!
//! **The VRAM copy is not touched.** The ring's write watch is one kernel
//! bitmap shared by two consumers through `vram_home::RingDirtyHub`: the
//! descriptor sync (`query_vk_ring_desc_dirty`) and the ring's VRAM shadow
//! copy (`take_vk_ring_vram_dirty_spans`, from `vk_arenas::sync_ring_vram`).
//! Every drain of either marks both bitmaps, so neither steals the other's
//! pages. With `NO_WW` the descriptor sync no longer drains the overlap, so
//! the VRAM copy's next take finds no fresh descriptor drain and drains the
//! whole ring itself (`vram=full` in the sync line's `ring_ww`, instead of
//! `rest`): every page of the ring, the overlap's constant uploads and
//! tables included, still reaches the card as before.

use std::cell::RefCell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering::*};

use crate::sharded::Sharded;

mod cbv;
mod native;

const VERIFY: &str = "VICTORY_VK_DESC_RING_HOOK_VERIFY";
const NO_WW: &str = "VICTORY_VK_DESC_RING_NO_WW";

/// The build the sites are for (its BLAKE3, hexadecimal).
pub const BUILD_1_0_2_1: &str = crate::fence_wait::BUILD_1_0_2_1;

const PAGE: usize = 4096;

/// The 16 bytes both builders start with, displaced whole by the detour:
/// `push r15; push r14; push r13; push r12; push rsi; push rdi; push rbp;
/// push rbx; sub rsp, 28h`.
pub const PROLOGUE: [u8; 16] = [
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x28,
];

/// One builder: its thunk's and body's image offsets, its length and BLAKE3
/// digest from thunk through body, and its callers' `call` instructions.
struct Site {
    name: &'static str,
    thunk: usize,
    body: usize,
    len: usize,
    blake3: &'static str,
    calls: &'static [usize],
}

const SITES: [Site; 2] = [
    Site {
        name: "builder 1",
        thunk: 0x4d9_efc0,
        body: 0x4d9_efd0,
        len: 560,
        blake3: "91d1c06fa1913a490cab08075e2ae4b4ace68507e2d9ee8b48b26ecd22f2616b",
        calls: &[0x3_21d3, 0x248_c413],
    },
    Site {
        name: "builder 2",
        thunk: 0x4ee_c8d0,
        body: 0x4ee_c8e0,
        len: 581,
        blake3: "061ff69a53b4e59126b498fa9d4753977253e767bd570fc9a1085c1a8292fed6",
        calls: &[0x248_c7d3],
    },
];

/// A switch read once from the environment: off unless set to non-empty,
/// non-`0`, non-`off`.
fn flag_off(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| {
        let v = v.to_string_lossy();
        let v = v.trim();
        !v.is_empty() && v != "0" && !v.eq_ignore_ascii_case("off")
    })
}

/// A switch read once from the environment: on unless set to `0` or `off`.
fn flag_on(name: &str) -> bool {
    std::env::var_os(name).is_none_or(|v| {
        let v = v.to_string_lossy();
        let v = v.trim();
        v.is_empty() || (v != "0" && !v.eq_ignore_ascii_case("off"))
    })
}

/// `VICTORY_VK_DESC_RING_HOOK_VERIFY` (default off).
pub fn verify_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| flag_off(VERIFY))
}

/// Whether the hooks go in: default on (`NO_WW` is on unless `=0`/`off`, or
/// enabled via `VERIFY` / `VICTORY_AB`).
pub fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| verify_on() || flag_on(NO_WW) || crate::ab::bit(NO_WW).is_some())
}

/// Builders detoured (2: both).
static INSTALLED: AtomicUsize = AtomicUsize::new(0);
/// What to call for each builder as it was (the detour's trampoline).
static ORIGINAL: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];

/// Whether both builders are hooked.
pub fn installed() -> bool {
    INSTALLED.load(Acquire) == SITES.len()
}

/// Compares both builders (thunk and body BLAKE3 digest, displaced prologue,
/// and their three calls) with the image at `base` (`size` bytes).
///
/// # Safety
/// The image is mapped at `base` for `size` bytes.
pub unsafe fn check(base: usize, size: usize) -> Result<(), String> {
    // SAFETY: caller's mapped image.
    unsafe { check_sites(&SITES, base, size) }
}

/// Verifies `sites` against the mapped image at `base` (`size` bytes).
///
/// # Safety
/// The image is mapped at `base` for `size` bytes.
unsafe fn check_sites(sites: &[Site], base: usize, size: usize) -> Result<(), String> {
    for s in sites {
        let end = s.thunk.checked_add(s.len).filter(|&e| e <= size);
        if end.is_none() {
            return Err(format!("{} lies outside the image", s.name));
        }
        let body_off = s
            .body
            .checked_sub(s.thunk)
            .filter(|&o| o + PROLOGUE.len() <= s.len);
        let Some(body_off) = body_off else {
            return Err(format!("{} body lies outside its span", s.name));
        };
        // SAFETY: inside the mapped image, by the check above.
        let found = unsafe { std::slice::from_raw_parts((base + s.thunk) as *const u8, s.len) };
        if found[body_off..body_off + PROLOGUE.len()] != PROLOGUE {
            return Err(format!("{} prologue differs at +{:#x}", s.name, s.body));
        }
        let got = blake3::hash(found).to_hex();
        if !got.as_str().eq_ignore_ascii_case(s.blake3) {
            return Err(format!(
                "{} differs (blake3 {}, not {})",
                s.name,
                got.as_str(),
                s.blake3
            ));
        }
        for &c in s.calls {
            if c + 5 > size {
                return Err(format!(
                    "{}'s call at +{c:#x} lies outside the image",
                    s.name
                ));
            }
            // SAFETY: inside the mapped image.
            let insn = unsafe { std::slice::from_raw_parts((base + c) as *const u8, 5) };
            let rel = i32::from_le_bytes(insn[1..5].try_into().expect("four bytes"));
            let to = (c + 5).wrapping_add_signed(rel as isize);
            if insn[0] != 0xE8 || to != s.thunk {
                return Err(format!(
                    "+{c:#x} is {insn:02x?}, not a call of {}'s thunk +{:#x}",
                    s.name, s.thunk
                ));
            }
        }
    }
    Ok(())
}

/// Puts both builders' hooks in for the build `blake3_hex` of the image at
/// `base` (`size` bytes), if a switch asks for them. `detour` places one
/// (victory-loader's `streamed_wcheap_hooks::detour`, which compares the
/// displaced bytes again and leaves the function as it was on an error).
/// Call before the title runs.
pub fn install(
    blake3_hex: &str,
    base: usize,
    size: usize,
    detour: impl Fn(usize, &[u8], &[usize], usize, &'static AtomicUsize) -> Result<(), String>,
) {
    if !wanted() {
        return;
    }
    if !blake3_hex.eq_ignore_ascii_case(BUILD_1_0_2_1) {
        tracing::info!("vk desc-ring-hook: no builder sites for this build, not hooked");
        return;
    }
    // SAFETY: the caller's image, mapped, not yet run.
    if let Err(why) = unsafe { check(base, size) } {
        tracing::warn!(%why, "vk desc-ring-hook: the builders are not as expected, not hooked");
        return;
    }
    let hooks: [usize; 2] = [
        builder1_hook as *const () as usize,
        builder2_hook as *const () as usize,
    ];
    let mut done = 0;
    for (i, s) in SITES.iter().enumerate() {
        match detour(base + s.body, &PROLOGUE, &[], hooks[i], &ORIGINAL[i]) {
            Ok(()) => {
                done += 1;
                tracing::info!(
                    "vk desc-ring-hook: {} at +{:#x} records the pages of its tables",
                    s.name,
                    s.body
                );
            }
            Err(error) => {
                tracing::warn!(%error, "vk desc-ring-hook: {} not hooked", s.name);
            }
        }
    }
    INSTALLED.store(done, Release);
    if ORIGINAL[0].load(Acquire) != 0 {
        // SAFETY: the caller's image, mapped for the process's life.
        unsafe { native::install(base, size) };
    }
    // SAFETY: the caller's image, mapped for the process's life.
    unsafe { cbv::install(base, size, &detour) };
    tracing::info!(
        verify = verify_on(),
        no_ww = flag_on(NO_WW),
        no_ww_ab = crate::ab::bit(NO_WW).is_some(),
        hooked = done,
        "vk desc-ring-hook: {}",
        if done == SITES.len() {
            "both builders in"
        } else {
            "not every builder in: the ring keeps GetWriteWatch"
        }
    );
    let spawned = std::thread::Builder::new()
        .name("desc-ring-hook".into())
        .spawn(|| {
            loop {
                std::thread::sleep(std::time::Duration::from_secs(10));
                tracing::info!("{}", line());
            }
        });
    if let Err(e) = spawned {
        tracing::warn!(%e, "vk desc-ring-hook: no thread for its line");
    }
}

// ---- the hooks -----------------------------------------------------------------

/// A builder's signature (Win64).
type Build = unsafe extern "system" fn(usize, *const u8, usize);

/// Builder 1 as hooked: ours ([`native`]), or, with that off, the original
/// between two marks: its pages before it runs (so a builder stalled inside a
/// fresh-block `Sleep(1)` never leaves write-watch visible stores unmarked across
/// a take), and again after it returns.
unsafe extern "system" fn builder1_hook(ctx: usize, record: *const u8, table: usize) {
    if let Some((title, mode)) = native::now() {
        // SAFETY: the title's arguments to its builder, whose hook is in; it
        // uses AVX itself, and `native::install` asked for it.
        unsafe { builder1_native(title, mode, ctx, record, table) };
        return;
    }
    // SAFETY: the detour stored the original before the hook could be
    // reached; it has this signature. The record is what it reads.
    unsafe {
        let span = pre_build(record, table);
        let original = std::mem::transmute::<usize, Build>(ORIGINAL[0].load(Acquire));
        original(ctx, record, table);
        post_build(0, record, table, span);
    }
}

/// Builder 1, ours.
///
/// # Safety
/// The title's arguments to its builder.
#[inline]
#[target_feature(enable = "avx")]
unsafe fn builder1_native(
    title: &native::Title,
    mode: native::Mode,
    ctx: usize,
    record: *const u8,
    table: usize,
) {
    // SAFETY: the caller's.
    unsafe {
        // (The comparison with the kernel needs the mark before the stores too.)
        let span = verify_on().then(|| pre_build(record, table));
        let built = if mode == native::Mode::Verify {
            title.build_verified(native::original(), ctx, record, table)
        } else {
            title.build::<false>(ctx, record, table)
        };
        mark_built(table, built.pages, &built.chunks);
        if let Some(span) = span {
            count_entries(record, span);
        }
        native::count(built);
    }
}

/// Builder 2 as hooked.
unsafe extern "system" fn builder2_hook(ctx: usize, record: *const u8, table: usize) {
    // SAFETY: as in `builder1_hook`.
    unsafe {
        let span = pre_build(record, table);
        let original = std::mem::transmute::<usize, Build>(ORIGINAL[1].load(Acquire));
        original(ctx, record, table);
        post_build(1, record, table, span);
    }
}

/// `VICTORY_VK_ARCH_A_SUBPAGE_DIRTY` (on; `=0` / `off` scans full 4 KiB pages):
/// track 8 × 512 B (16-slot) sub-page dirty bits per descriptor page in
/// `Region` so `sync_pages_from` -> `arch_a::stage` only scans dirty chunks
/// instead of all 128 slots. Any non-hook / full-page / retry / fallback write
/// sets `0xFF` so zero dirty slots can ever be missed.
#[inline]
pub(crate) fn subpage_dirty_on() -> bool {
    crate::toggled!("VICTORY_VK_ARCH_A_SUBPAGE_DIRTY", on)
}

/// Computes the 8-bit chunk mask (bit `c` = bytes `[c*512, (c+1)*512)`, i.e.
/// 16 × 32-byte slots) covering `[from, to)` clipped to `page_va..page_va+4096`.
#[inline]
pub(crate) fn chunk_mask_for_range(page_va: usize, from: usize, to: usize) -> u8 {
    let f = from.max(page_va);
    let t = to.min(page_va + PAGE);
    if f >= t {
        return 0;
    }
    let lo = (f - page_va) >> 9;
    let hi = (t - 1 - page_va) >> 9;
    (((1u16 << (hi - lo + 1)) - 1) << lo) as u8
}

/// A table's pages and its largest slot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Span {
    /// Bit `i`: the page `(table & !0xfff) + i * 4096` was written (a table
    /// reaches at most 0x7fe0 + 32 bytes past its start: 9 pages).
    pub pages: u16,
    /// Per-page 8-bit sub-page chunk mask (bit `c` = 512 B / 16 slots).
    pub chunks: [u8; 9],
    /// The largest slot an entry wrote (0 with no entries).
    pub max_slot: u32,
    /// The entries.
    pub entries: u32,
}

/// The record's entry count: its three section counts (+0xb, +0xd, +0xf).
pub(crate) fn entry_count(header: &[u8; 0x18]) -> usize {
    usize::from(header[0xb]) + usize::from(header[0xd]) + usize::from(header[0xf])
}

/// The pages a table at `table` gets from `entries` (packed little-endian
/// `u32`s, as from +0x18 of the record): entry `e` writes 32 bytes at
/// `table + ((e >> 11) & 0x7fe0)`.
pub(crate) fn table_span(table: usize, entries: &[u8]) -> Span {
    let lo = table & (PAGE - 1);
    let mut s = Span::default();
    for e in entries.chunks_exact(4) {
        let e = u32::from_le_bytes([e[0], e[1], e[2], e[3]]);
        let off = ((e >> 11) & 0x7fe0) as usize;
        s.max_slot = s.max_slot.max((off / 32) as u32);
        s.entries += 1;
        let a = lo + off;
        let b = a + 31;
        let pa = a >> 12;
        let pb = b >> 12;
        s.pages |= (1 << pa) | (1 << pb);
        if pa < s.chunks.len() {
            s.chunks[pa] |= 1u8 << ((a >> 9) & 7);
        }
        if pb < s.chunks.len() {
            s.chunks[pb] |= 1u8 << ((b >> 9) & 7);
        }
    }
    s
}

/// Computes the builder's span and, unless TLS-batched post-marks are active,
/// pre-marks its pages before `original` writes them.
///
/// # Safety
/// `record` is the record the builder is about to read.
unsafe fn pre_build(record: *const u8, table: usize) -> Span {
    // SAFETY: the builder reads these same bytes.
    let header = unsafe { &*record.cast::<[u8; 0x18]>() };
    let n = entry_count(header);
    // SAFETY: as above: its entries follow the header.
    let entries = unsafe { std::slice::from_raw_parts(record.add(0x18), n * 4) };
    let span = table_span(table, entries);
    if (verify_on() || !tls_marks_on())
        && let Some(r) = REGION.get()
    {
        let _ = r.mark_pages(table & !(PAGE - 1), span.pages);
    }
    span
}

/// Post-marks the builder's pages after `original` returns and updates counters.
///
/// # Safety
/// `record` is the record the builder just read (its header and entries).
unsafe fn post_build(which: usize, record: *const u8, table: usize, span: Span) {
    mark_built(table, span.pages, &span.chunks);
    crate::hot_count::add(&BUILDS[which], 1);
    if verify_on() {
        // SAFETY: the caller's.
        unsafe { count_entries(record, span) };
    }
}

/// `VICTORY_DESC_MARK_TLS` (on; `=0`: every table build marks immediately).
/// Bypassed automatically whenever [`verify_on`] is true so `VERIFY=1`'s
/// per-take `GetWriteWatch` comparison sees each table as soon as it is built.
#[inline]
fn tls_marks_on() -> bool {
    crate::toggled!("VICTORY_DESC_MARK_TLS", on)
}

/// Thread-local batch capacity: 16 distinct 64-page words (4 MiB of descriptor
/// pages) before an automatic flush.
const TLS_MARKS_CAP: usize = 16;

/// Thread-local batch of `(word_index, page_bitmask)` marks accumulated by
/// [`mark_built`] and flushed with a single `SeqCst` fence on `Side::close()` /
/// `Side::discard()` / `ExecuteCommandLists` (or on overflow / thread exit).
struct TlsMarks {
    len: u8,
    entries: [(u32, u64); TLS_MARKS_CAP],
}

impl TlsMarks {
    const fn new() -> Self {
        Self {
            len: 0,
            entries: [(0, 0); TLS_MARKS_CAP],
        }
    }

    #[inline]
    fn push_word(&mut self, r: &Region, w: u32, bits: u64) {
        if bits == 0 {
            return;
        }
        let n = usize::from(self.len);
        for entry in &mut self.entries[..n] {
            if entry.0 == w {
                entry.1 |= bits;
                return;
            }
        }
        if n == TLS_MARKS_CAP {
            self.flush_into(r);
        }
        let idx = usize::from(self.len);
        self.entries[idx] = (w, bits);
        self.len += 1;
    }

    /// Batches `mask`'s pages starting at page-aligned `first` into `self`
    /// when all 16 potential pages lie inside `r` and `mask != 0`; returns
    /// `false` if the caller should fall back to immediate `r.mark_pages`.
    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    fn try_push_pages(&mut self, r: &Region, first: usize, mask: u16) -> bool {
        if mask == 0 || first < r.base || first.saturating_add(16 * PAGE) > r.end() {
            return false;
        }
        self.push_pages_unchecked(r, first, mask)
    }

    /// Same as [`Self::try_push_pages`] when the caller already verified
    /// `mask != 0 && first >= r.base && first.saturating_add(16 * PAGE) <= r.end()`.
    #[inline]
    fn push_pages_unchecked(&mut self, r: &Region, first: usize, mask: u16) -> bool {
        const _: () = assert!(PAGE == 1 << 12);
        let p0 = (first - r.base) >> 12;
        let Ok(w) = u32::try_from(p0 >> 6) else {
            return false;
        };
        let shift = p0 & 63;
        let lo = u64::from(mask) << shift;
        let hi = if shift > 48 {
            u64::from(mask) >> (64 - shift)
        } else {
            0
        };
        if lo != 0 {
            self.push_word(r, w, lo);
        }
        if hi != 0 {
            self.push_word(r, w + 1, hi);
        }
        true
    }

    /// Publishes every buffered word into `r` behind a single `SeqCst` fence
    /// (when `r.lazy`) and empties the buffer.
    #[inline]
    fn flush_into(&mut self, r: &Region) {
        let n = usize::from(self.len);
        if n == 0 {
            return;
        }
        if r.lazy {
            std::sync::atomic::fence(SeqCst);
        }
        for &(w, bits) in &self.entries[..n] {
            r.set_after_fence(w as usize, bits);
        }
        self.len = 0;
    }
}

/// Thread-exit guard so pending TLS marks are published even if a thread exits
/// without closing a command list.
struct TlsMarksGuard(RefCell<TlsMarks>);

impl Drop for TlsMarksGuard {
    fn drop(&mut self) {
        let buf = self.0.get_mut();
        if buf.len != 0 {
            if let Some(r) = REGION.get() {
                buf.flush_into(r);
            } else {
                buf.len = 0;
            }
        }
    }
}

thread_local! {
    static TLS_MARKS: TlsMarksGuard = const { TlsMarksGuard(RefCell::new(TlsMarks::new())) };
}

/// Flushes any descriptor-table page marks buffered in this thread's TLS batch
/// into [`REGION`] with a single `SeqCst` fence. Instant no-op when empty.
///
/// Called on `Side::close()` / `Side::discard()` and `ExecuteCommandLists`
/// entry so every table built while recording a list is marked before the list
/// can ever reach `ExecuteCommandLists` -> `sync_heaps` -> [`Region::take`].
#[inline]
pub(crate) fn flush_tls() {
    let _ = TLS_MARKS.try_with(|g| {
        let mut buf = g.0.borrow_mut();
        if buf.len == 0 {
            return;
        }
        if let Some(r) = REGION.get() {
            buf.flush_into(r);
        } else {
            buf.len = 0;
        }
    });
}

/// Marks the pages (and exact 512 B sub-page chunk masks) of a table that is
/// filled.
#[inline]
fn mark_built(table: usize, pages: u16, chunks: &[u8; 9]) {
    match REGION.get() {
        Some(r) => {
            let first = table & !(PAGE - 1);
            if pages != 0 && first >= r.base && first.saturating_add(16 * PAGE) <= r.end() {
                // Sub-page chunk masks are always written BEFORE the page bit
                // (or before the TLS flush's SeqCst fence -> page bit).
                let p0 = (first - r.base) >> 12;
                let mut m = pages;
                while m != 0 {
                    let i = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let cm = chunks.get(i).copied().filter(|&c| c != 0).unwrap_or(0xFF);
                    r.mark_subpage(p0 + i, cm);
                }
                if tls_marks_on() && !verify_on() {
                    let pushed = TLS_MARKS
                        .try_with(|g| g.0.borrow_mut().push_pages_unchecked(r, first, pages))
                        .unwrap_or(false);
                    if pushed {
                        return;
                    }
                }
            }
            if !r.mark_pages_with_chunks(first, pages, chunks) {
                OUTSIDE.add(1);
            }
        }
        None => EARLY.add(1),
    }
}

/// `VERIFY`'s counts of a table's entries.
///
/// # Safety
/// As for [`post_build`].
unsafe fn count_entries(record: *const u8, span: Span) {
    ENTRIES.add(u64::from(span.entries));
    // SAFETY: the builder just read this header.
    let header = unsafe { &*record.cast::<[u8; 0x18]>() };
    let alloc = u32::from(u16::from_le_bytes([header[8], header[9]]));
    if span.entries != 0 && span.max_slot >= alloc {
        OVER_ALLOC.add(1);
    }
}

/// Pre-marks the pages of `[at, at + len)` before one of our own stores lands.
#[inline]
#[allow(dead_code)]
pub(crate) fn api_will_write(at: u64, len: u64) {
    if let Some(r) = REGION.get() {
        r.mark_early(at as usize, len as usize);
    }
}

/// One of our own stores of `len` bytes at `at` (a record made, a copy)
/// landed: its pages are marked. Call after the bytes are stored.
#[inline]
pub(crate) fn api_wrote(at: u64, len: u64) {
    if let Some(r) = REGION.get()
        && r.mark_range(at as usize, len as usize)
    {
        crate::hot_count::add(&API_WRITES, 1);
    }
}

/// Runs `store` wrapped in pre- and post-marks if `[at, at + len)` overlaps
/// the followed placed view heap, computing `REGION.get()` and `page_range`
/// once instead of twice.
#[inline]
pub(crate) fn api_write<T>(at: u64, len: u64, store: impl FnOnce() -> T) -> T {
    let Some(r) = REGION.get() else {
        return store();
    };
    let from = at as usize;
    let to = from.saturating_add(len as usize);
    let Some((p0, p1)) = r.page_range(from, to) else {
        return store();
    };
    for p in p0..p1 {
        r.mark_subpage(p, chunk_mask_for_range(r.va(p), from, to));
    }
    for (w, m) in word_masks(p0, p1) {
        if !r.lazy || r.words[w].load(Relaxed) & m != m {
            r.words[w].fetch_or(m, Release);
        }
    }
    let out = store();
    for p in p0..p1 {
        r.mark_subpage(p, chunk_mask_for_range(r.va(p), from, to));
    }
    r.set_range(p0, p1);
    crate::hot_count::add(&API_WRITES, 1);
    out
}

// ---- the bitset --------------------------------------------------------------

/// A heap's 4 KiB pages, one bit each, set by the hooks and our own stores
/// and drained by the descriptor take.
pub(crate) struct Region {
    /// The first page's address and the heap's own start.
    base: usize,
    start: usize,
    pages: usize,
    /// Whether a mark that is there already is left alone ([`Region::set`]).
    lazy: bool,
    words: Box<[AtomicU64]>,
    /// One byte per 4 KiB page: bit `c` in `0..8` marks 512 B (16 × 32-byte
    /// slots) dirty. Written before the page bit; drained with `swap(0, AcqRel)`
    /// after `take`'s `SeqCst` fence.
    subpages: Box<[AtomicU8]>,
}

/// `VICTORY_DESC_MARK_LAZY` (on; `=0`: every mark is a locked add, as before).
fn lazy_marks() -> bool {
    crate::toggled!("VICTORY_DESC_MARK_LAZY", on)
}

/// The pieces of the page range `[p0, p1)`: each word index with the mask
/// of its pages in the range.
fn word_masks(p0: usize, p1: usize) -> impl Iterator<Item = (usize, u64)> {
    let (w0, w1) = (p0 >> 6, p1.div_ceil(64));
    (w0..w1.max(w0)).filter_map(move |w| {
        let lo = (w << 6).max(p0);
        let hi = ((w + 1) << 6).min(p1);
        (lo < hi).then(|| {
            let n = hi - lo;
            let m = if n == 64 {
                !0u64
            } else {
                ((1u64 << n) - 1) << (lo & 63)
            };
            (w, m)
        })
    })
}

impl Region {
    /// The pages of `[start, start + len)`.
    pub(crate) fn new(start: usize, len: usize) -> Self {
        Self::with(start, len, lazy_marks())
    }

    fn with(start: usize, len: usize, lazy: bool) -> Self {
        let base = start & !(PAGE - 1);
        let pages = (start + len - base).div_ceil(PAGE);
        Region {
            base,
            start,
            pages,
            lazy,
            words: (0..pages.div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
            subpages: (0..pages).map(|_| AtomicU8::new(0)).collect(),
        }
    }

    /// Marks 512 B sub-page chunk bits `mask` for page `p`.
    #[inline]
    fn mark_subpage(&self, p: usize, mask: u8) {
        if mask == 0 {
            return;
        }
        if let Some(slot) = self.subpages.get(p)
            && (!self.lazy || slot.load(Relaxed) & mask != mask)
        {
            slot.fetch_or(mask, Release);
        }
    }

    /// Drains and returns the 8-bit sub-page chunk mask for page `p`.
    /// Returns `0xFF` (full page) if the byte was unexpectedly `0` so a dirty
    /// slot can never be skipped.
    #[inline]
    fn drain_subpage(&self, p: usize) -> u8 {
        match self.subpages.get(p) {
            Some(slot) => {
                let m = slot.swap(0, AcqRel);
                if m == 0 { 0xFF } else { m }
            }
            None => 0xFF,
        }
    }

    fn end(&self) -> usize {
        self.base + self.pages * PAGE
    }

    /// The page indices of `[from, to)` inside the region.
    fn page_range(&self, from: usize, to: usize) -> Option<(usize, usize)> {
        let (f, t) = (from.max(self.base), to.min(self.end()));
        (f < t).then(|| ((f - self.base) / PAGE, (t - self.base).div_ceil(PAGE)))
    }

    /// Whether `[from, to)` lies inside the region.
    pub(crate) fn contains(&self, from: usize, to: usize) -> bool {
        from >= self.base && to <= self.end() && from < to
    }

    /// The address of page `p`.
    fn va(&self, p: usize) -> usize {
        self.base + p * PAGE
    }

    /// Sets `bits` of word `w`, after the bytes they stand for were stored
    /// and (when `self.lazy`) after a full `SeqCst` fence has already run.
    #[inline]
    fn set_after_fence(&self, w: usize, bits: u64) {
        let word = &self.words[w];
        if self.lazy && word.load(Relaxed) & bits == bits {
            return;
        }
        word.fetch_or(bits, Release);
    }

    /// Sets the bits for page range `[p0, p1)`, issuing at most one `SeqCst`
    /// fence across all touched 64-page words.
    #[inline]
    fn set_range(&self, p0: usize, p1: usize) {
        if self.lazy {
            std::sync::atomic::fence(SeqCst);
        }
        for (w, m) in word_masks(p0, p1) {
            self.set_after_fence(w, m);
        }
    }

    /// Marks the pages `first + i * 4096` of `mask`'s bits with `0xFF` full
    /// sub-page masks; false if none of them is in the region.
    pub(crate) fn mark_pages(&self, first: usize, mask: u16) -> bool {
        self.mark_pages_with_chunks(first, mask, &[0xFF; 9])
    }

    /// Marks the pages `first + i * 4096` of `mask`'s bits with per-page
    /// sub-page masks from `chunks`; false if none of them is in the region.
    ///
    /// No mark is lost: sub-page bits, the bytes' stores, a single full fence
    /// (hoisted out of the per-word loop), then the look at each word, against
    /// a drain's clearing of the bit, a full fence, then its drain of the
    /// sub-page mask and reads of the bytes.
    pub(crate) fn mark_pages_with_chunks(&self, first: usize, mask: u16, chunks: &[u8; 9]) -> bool {
        if mask == 0 {
            return false;
        }
        // Fast path (99.9%+ of calls): all 16 potential pages lie inside the
        // region, so the mask shifts straight into 1 or 2 bitset words with no
        // per-bit loop.
        if first >= self.base && first.saturating_add(16 * PAGE) <= self.end() {
            const _: () = assert!(PAGE == 1 << 12);
            let p0 = (first - self.base) >> 12;
            let mut m = mask;
            while m != 0 {
                let i = m.trailing_zeros() as usize;
                m &= m - 1;
                let cm = chunks.get(i).copied().filter(|&c| c != 0).unwrap_or(0xFF);
                self.mark_subpage(p0 + i, cm);
            }
            let w = p0 >> 6;
            let shift = p0 & 63;
            let lo = u64::from(mask) << shift;
            let hi = if shift > 48 {
                u64::from(mask) >> (64 - shift)
            } else {
                0
            };
            if self.lazy {
                std::sync::atomic::fence(SeqCst);
            }
            if lo != 0 {
                self.set_after_fence(w, lo);
            }
            if hi != 0 {
                self.set_after_fence(w + 1, hi);
            }
            return true;
        }
        self.mark_pages_slow(first, mask, chunks)
    }

    /// Clipped/boundary fallback for [`Self::mark_pages_with_chunks`].
    #[cold]
    fn mark_pages_slow(&self, first: usize, mask: u16, chunks: &[u8; 9]) -> bool {
        let (mut word, mut bits, mut any) = (usize::MAX, 0u64, false);
        let mut fenced = !self.lazy;
        let mut m = mask;
        while m != 0 {
            let i = m.trailing_zeros() as usize;
            m &= m - 1;
            let va = first.wrapping_add(i * PAGE);
            if va < self.base || va >= self.end() {
                continue;
            }
            let p = (va - self.base) / PAGE;
            let cm = chunks.get(i).copied().filter(|&c| c != 0).unwrap_or(0xFF);
            self.mark_subpage(p, cm);
            if p >> 6 != word {
                if bits != 0 {
                    if !fenced {
                        std::sync::atomic::fence(SeqCst);
                        fenced = true;
                    }
                    self.set_after_fence(word, bits);
                }
                (word, bits) = (p >> 6, 0);
            }
            bits |= 1 << (p & 63);
            any = true;
        }
        if bits != 0 {
            if !fenced {
                std::sync::atomic::fence(SeqCst);
            }
            self.set_after_fence(word, bits);
        }
        any
    }

    /// Marks the pages of `[at, at + len)`; false if none is in the region.
    pub(crate) fn mark_range(&self, at: usize, len: usize) -> bool {
        let to = at.saturating_add(len);
        let Some((p0, p1)) = self.page_range(at, to) else {
            return false;
        };
        for p in p0..p1 {
            self.mark_subpage(p, chunk_mask_for_range(self.va(p), at, to));
        }
        self.set_range(p0, p1);
        true
    }

    /// [`Region::mark_range`] ahead of the stores. No fence: a drain that takes a
    /// mark seen here meets the one after the stores, or that one is made anew.
    #[allow(dead_code)]
    fn mark_early(&self, at: usize, len: usize) {
        let to = at.saturating_add(len);
        let Some((p0, p1)) = self.page_range(at, to) else {
            return;
        };
        for p in p0..p1 {
            self.mark_subpage(p, chunk_mask_for_range(self.va(p), at, to));
        }
        for (w, m) in word_masks(p0, p1) {
            if !self.lazy || self.words[w].load(Relaxed) & m != m {
                self.words[w].fetch_or(m, Release);
            }
        }
    }

    /// Drains the marks of `[from, to)`'s pages, calling `f` with each
    /// marked page's index (and draining its sub-page mask to 0).
    pub(crate) fn take(&self, from: usize, to: usize, mut f: impl FnMut(usize)) {
        self.take_with_subpages(from, to, |p, _| f(p));
    }

    /// Drains the marks and 8-bit sub-page chunk masks of `[from, to)`'s pages.
    pub(crate) fn take_with_subpages(&self, from: usize, to: usize, mut f: impl FnMut(usize, u8)) {
        let Some((p0, p1)) = self.page_range(from, to) else {
            return;
        };
        for (w, m) in word_masks(p0, p1) {
            // A clean word is left alone (no line taken for writing); a
            // mark after this load waits for the next drain.
            if self.words[w].load(Relaxed) & m == 0 {
                continue;
            }
            let mut bits = self.words[w].fetch_and(!m, AcqRel) & m;
            // (Before the marked bytes are read: [`Region::set`].)
            std::sync::atomic::fence(SeqCst);
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let p = (w << 6) + b;
                let sm = self.drain_subpage(p);
                f(p, sm);
            }
        }
    }
}

/// The placed view heap's pages (the first one made while the hooks are
/// wanted).
static REGION: OnceLock<Region> = OnceLock::new();

/// The title placed a shader-visible view heap at `[start, start + len)`.
/// Its pages start marked (not under `VERIFY`, whose first take would call
/// them all extra): tables a builder filled in its memory before the heap
/// was made (`early`) are synced at the first take as well.
pub(crate) fn heap_placed(start: usize, len: usize) {
    if !wanted() || len == 0 {
        return;
    }
    let r = Region::new(start, len);
    if !verify_on() {
        for w in r.words.iter() {
            w.store(!0, Relaxed);
        }
        for s in r.subpages.iter() {
            s.store(0xFF, Relaxed);
        }
    }
    if REGION.set(r).is_ok() {
        tracing::info!(
            start = format_args!("{start:#x}"),
            end = format_args!("{:#x}", start + len),
            pages = len.div_ceil(PAGE),
            ring = ?crate::vram_home::vk_ring_bounds().map(|(a, b)| (format!("{a:#x}"), format!("{b:#x}"))),
            "vk desc-ring-hook: the placed view heap's pages are followed"
        );
    } else {
        tracing::info!(
            start = format_args!("{start:#x}"),
            len,
            "vk desc-ring-hook: another placed view heap, not followed"
        );
    }
}

// ---- the take's side ---------------------------------------------------------

/// How the descriptor take learns a ring range's written pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RingMode {
    /// `GetWriteWatch`, as before (no hooks, or a range they don't cover).
    Ww,
    /// `GetWriteWatch`, and the hooks' marks of the range dropped (the
    /// hooks are in, `NO_WW` off in this phase).
    WwDrain,
    /// The hooks' marks alone (`NO_WW`).
    NoWw,
    /// Both, compared (`VERIFY`); `GetWriteWatch`'s pages are synced.
    Verify,
}

/// Whether `NO_WW` may be taken: the descriptor feed (which takes exact
/// ranges from the hub) is off.
fn no_ww_allowed() -> bool {
    static OK: OnceLock<bool> = OnceLock::new();
    *OK.get_or_init(|| {
        let ok = !victory_mem::desc_feed::desc_wanted();
        if !ok && flag_on(NO_WW) {
            tracing::warn!(
                "vk desc-ring-hook: {NO_WW} refused with the descriptor feed on; GetWriteWatch as before"
            );
        }
        ok
    })
}

/// Whether the descriptor sync is exclusively using the hook bitset (`NoWw`)
/// and never reads `vram_home::RingDirtyHub::desc_dirty`.
/// False when `VICTORY_VK_DESC_RING_NO_WW` is an active A/B switch so a
/// mid-run flip back to `WwDrain` never loses pages drained during `NoWw`.
#[inline]
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn no_ww_active() -> bool {
    static STATIC_ON: OnceLock<bool> = OnceLock::new();
    let static_on = *STATIC_ON.get_or_init(|| {
        !verify_on() && no_ww_allowed() && crate::ab::bit(NO_WW).is_none() && flag_on(NO_WW)
    });
    static_on && installed() && REGION.get().is_some()
}

/// The mode for the take of the ring range `[from, to)`.
pub(crate) fn ring_mode(from: usize, to: usize) -> RingMode {
    if !installed() {
        return RingMode::Ww;
    }
    let Some(r) = REGION.get() else {
        return RingMode::Ww;
    };
    if !r.contains(from, to) {
        return RingMode::Ww;
    }
    if verify_on() {
        return RingMode::Verify;
    }
    if no_ww_allowed() && crate::toggled!("VICTORY_VK_DESC_RING_NO_WW", on) {
        RingMode::NoWw
    } else {
        RingMode::WwDrain
    }
}

/// `NO_WW`: the written pages of `[from, to)` from the marks, each clipped
/// to the range, to `on_page(pf, pt, subpage_mask)`.
pub(crate) fn drain_ring(from: usize, to: usize, mut on_page: impl FnMut(usize, usize, u8)) {
    let Some(r) = REGION.get() else {
        return;
    };
    let use_sub = subpage_dirty_on();
    let mut n = 0u64;
    r.take_with_subpages(from, to, |p, sm| {
        let va = r.va(p);
        let (pf, pt) = (va.max(from), (va + PAGE).min(to));
        if pf < pt {
            on_page(pf, pt, if use_sub { sm } else { 0xFF });
            n += 1;
        }
    });
    NOWW_TAKES.add(1);
    NOWW_PAGES.add(n);
}

/// `WwDrain`: the marks of `[from, to)` dropped (`GetWriteWatch` answered).
pub(crate) fn drop_marks(from: usize, to: usize) {
    if let Some(r) = REGION.get() {
        r.take(from, to, |_| {});
        WW_TAKES.add(1);
    }
}

// ---- the comparison (VERIFY) ---------------------------------------------------

/// One part's counts since the last line (pages).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PartCounts {
    pub takes: u64,
    pub ww: u64,
    pub hook: u64,
    pub both: u64,
    /// Written by the kernel's word, named by no hook that take or the next.
    pub missed: u64,
    /// The kernel's page of a take that a hook named only at the next.
    pub late: u64,
    /// Named by a hook, written by the kernel's word neither that take nor
    /// the next.
    pub extra: u64,
    /// A hook's page of a take that the kernel named only at the next.
    pub late_ww: u64,
}

/// The pages still owed an answer from the last take: the kernel's that no
/// hook named (`miss`) and the hooks' that the kernel did not (`extra`),
/// one bit per region page.
pub(crate) struct Parity {
    miss: Vec<u64>,
    extra: Vec<u64>,
}

impl Parity {
    pub(crate) fn new(words: usize) -> Self {
        Parity {
            miss: vec![0; words],
            extra: vec![0; words],
        }
    }

    /// One take of pages `[p0, p1)`: `ww` and `hook` hold its pages (only
    /// those bits are read). The missed pages it confirms go to `missed`.
    pub(crate) fn take(
        &mut self,
        p0: usize,
        p1: usize,
        ww: &[u64],
        hook: &[u64],
        c: &mut PartCounts,
        missed: &mut Vec<usize>,
    ) {
        c.takes += 1;
        for (w, m) in word_masks(p0, p1) {
            let (wv, hv) = (ww[w] & m, hook[w] & m);
            let (pm, pe) = (self.miss[w] & m, self.extra[w] & m);
            let conf_miss = pm & !hv;
            let conf_extra = pe & !wv;
            c.ww += u64::from(wv.count_ones());
            c.hook += u64::from(hv.count_ones());
            c.both += u64::from((wv & hv).count_ones());
            c.missed += u64::from(conf_miss.count_ones());
            c.late += u64::from((pm & hv).count_ones());
            c.extra += u64::from(conf_extra.count_ones());
            c.late_ww += u64::from((pe & wv).count_ones());
            let mut b = conf_miss;
            while b != 0 {
                missed.push((w << 6) + b.trailing_zeros() as usize);
                b &= b - 1;
            }
            // A page one side names now as the late answer to the other's
            // last take is settled, not owed again.
            self.miss[w] = (self.miss[w] & !m) | (wv & !hv & !pe);
            self.extra[w] = (self.extra[w] & !m) | (hv & !wv & !pm);
        }
    }
}

/// The comparison's state: the parity (one region-wide set, the parts'
/// pages are disjoint), scratch bit vectors, counts and samples left.
struct Verify {
    parity: Parity,
    ww: Vec<u64>,
    hook: Vec<u64>,
    ring: PartCounts,
    stat: PartCounts,
    samples: u32,
}

static VERIFY_STATE: std::sync::Mutex<Option<Verify>> = std::sync::Mutex::new(None);

/// Records changed on pages synced as missed (`DESC_MISS`), by page, until
/// the take that confirms the miss reads them. The sync of a take's pages
/// is done before the next take begins (the own take syncs its pages
/// itself and joins the background batch first; the background poll takes
/// again only once its batch is done), so a confirmed page's count is here;
/// [`UNNAMED_CHANGED`] counts every such page's records regardless.
static MISS_CHANGED: std::sync::Mutex<Option<std::collections::HashMap<usize, (u64, u64)>>> =
    std::sync::Mutex::new(None);
/// More than this many pages waiting (pages named late are never asked
/// for): the map starts again.
const MISS_CHANGED_CAP: usize = 1 << 16;

/// The missed pages logged in full per run (tagged vs untagged-changed).
const SAMPLES_TAGGED: u64 = 16;
const SAMPLES_UNTAGGED: u64 = 8;
static SAMPLE_TAGGED_N: AtomicU64 = AtomicU64::new(0);
static SAMPLE_UNTAGGED_N: AtomicU64 = AtomicU64::new(0);

/// The sync read a page synced as missed (`from` inside it) and found
/// `changed` records changed there; `bytes` are the frozen page bytes synced.
pub(crate) fn miss_synced(from: usize, changed: u64, bytes: &[u8]) {
    let part = usize::from(
        !crate::vram_home::vk_ring_bounds().is_some_and(|(a, b)| (a..b).contains(&from)),
    );
    UNNAMED_SYNCED[part].fetch_add(1, Relaxed);
    UNNAMED_CHANGED[part].fetch_add(changed, Relaxed);
    let mut tagged = 0u64;
    let mut zeros = 0u64;
    let mut first_tagged: Option<(usize, [u32; 8])> = None;
    let mut first_nonzero: Option<(usize, [u32; 8])> = None;
    if changed != 0
        && let Some(r) = REGION.get()
    {
        let skew = from.wrapping_sub(r.start) & 31;
        let mut off = (32 - skew) & 31;
        while off + 32 <= bytes.len() {
            let w: [u32; 8] = std::array::from_fn(|k| {
                u32::from_le_bytes(
                    bytes[off + 4 * k..off + 4 * k + 4]
                        .try_into()
                        .expect("4 bytes"),
                )
            });
            if w[0] == crate::descriptor::VIEW_TAG {
                tagged += 1;
                if first_tagged.is_none() {
                    first_tagged = Some((from.wrapping_add(off).wrapping_sub(r.start) / 32, w));
                }
            } else if w == [0; 8] {
                zeros += 1;
            } else if first_nonzero.is_none() {
                first_nonzero = Some((from.wrapping_add(off).wrapping_sub(r.start) / 32, w));
            }
            off += 32;
        }
        if tagged != 0 {
            UNNAMED_TAGGED[part].fetch_add(tagged, Relaxed);
            UNNAMED_TAGGED_PAGES[part].fetch_add(1, Relaxed);
            if SAMPLE_TAGGED_N.fetch_add(1, Relaxed) < SAMPLES_TAGGED {
                let (slot, w) = first_tagged.unwrap_or((0, [0; 8]));
                tracing::info!(
                    part = if part == 0 { "ring" } else { "static" },
                    va = format_args!("{from:#x}"),
                    changed,
                    tagged_slots = tagged,
                    zero_slots = zeros,
                    first_tagged_slot = slot,
                    words = format_args!("{w:08x?}"),
                    "vk desc-ring-hook: missed page TAGGED"
                );
            }
        } else if SAMPLE_UNTAGGED_N.fetch_add(1, Relaxed) < SAMPLES_UNTAGGED {
            let (slot, w) = first_nonzero.unwrap_or((0, [0; 8]));
            tracing::info!(
                part = if part == 0 { "ring" } else { "static" },
                va = format_args!("{from:#x}"),
                changed,
                zero_slots = zeros,
                first_nonzero_slot = slot,
                words = format_args!("{w:08x?}"),
                "vk desc-ring-hook: missed page untagged-changed"
            );
        }
    }
    let mut g = MISS_CHANGED.lock().unwrap_or_else(|e| e.into_inner());
    let m = g.get_or_insert_with(Default::default);
    if m.len() >= MISS_CHANGED_CAP {
        m.clear();
    }
    let e = m.entry(from & !(PAGE - 1)).or_default();
    e.0 += changed;
    e.1 += tagged;
}

/// Takes the changed-record counts of `pages` (addresses) out of
/// [`MISS_CHANGED`]: `(records, pages with any, tagged, pages with tagged)`.
fn changed_on(pages: &[usize]) -> (u64, u64, u64, u64) {
    let mut g = MISS_CHANGED.lock().unwrap_or_else(|e| e.into_inner());
    let Some(m) = g.as_mut() else {
        return (0, 0, 0, 0);
    };
    let (mut records, mut with, mut tagged, mut with_tagged) = (0u64, 0u64, 0u64, 0u64);
    for p in pages {
        if let Some((c, t)) = m.remove(p) {
            records += c;
            with += u64::from(c != 0);
            tagged += t;
            with_tagged += u64::from(t != 0);
        }
    }
    (records, with, tagged, with_tagged)
}

/// Clears `[p0, p1)`'s bits of `v`.
fn clear(v: &mut [u64], p0: usize, p1: usize) {
    for (w, m) in word_masks(p0, p1) {
        v[w] &= !m;
    }
}

/// Sets the bits of the pages of `[from, to)` (clipped to `[p0, p1)`).
fn set_pages(r: &Region, v: &mut [u64], from: usize, to: usize, p0: usize, p1: usize) {
    if let Some((a, b)) = r.page_range(from, to) {
        for (w, m) in word_masks(a.max(p0), b.min(p1)) {
            v[w] |= m;
        }
    }
}

/// Which part a comparison is of.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Part {
    Ring,
    Static,
}

/// `VERIFY`, one part's take of `[from, to)`: `ranges` are the pages the
/// kernel (or the CPU watch) says were written. Ranges of pages no hook has
/// named become `DESC_MISS` (split by page), so the sync counts their
/// changed records.
fn verify_part(part: Part, from: usize, to: usize, ranges: &mut Vec<(usize, usize, u8)>) {
    let Some(r) = REGION.get() else {
        return;
    };
    let Some((p0, p1)) = r.page_range(from, to) else {
        return;
    };
    let mut g = VERIFY_STATE.lock().unwrap_or_else(|e| e.into_inner());
    let st = g.get_or_insert_with(|| Verify {
        parity: Parity::new(r.words.len()),
        ww: vec![0; r.words.len()],
        hook: vec![0; r.words.len()],
        ring: PartCounts::default(),
        stat: PartCounts::default(),
        samples: 0,
    });
    clear(&mut st.ww, p0, p1);
    clear(&mut st.hook, p0, p1);
    for &(f, t, _) in ranges.iter() {
        set_pages(r, &mut st.ww, f, t, p0, p1);
    }
    let hook = &mut st.hook;
    r.take(from, to, |p| hook[p >> 6] |= 1 << (p & 63));
    // The ranges on pages the hooks have not named (this take, or the last
    // as a page the kernel names late), as `DESC_MISS`.
    let unnamed = |p: usize| (st.hook[p >> 6] | st.parity.extra[p >> 6]) & (1 << (p & 63)) == 0;
    let mut out: Vec<(usize, usize, u8)> = Vec::with_capacity(ranges.len());
    for &(f, t, kind) in ranges.iter() {
        if kind != crate::vram_home::DESC_PAGE || r.page_range(f, t).is_none() {
            out.push((f, t, kind));
            continue;
        }
        let mut a = f;
        while a < t {
            let b = ((a & !(PAGE - 1)) + PAGE).min(t);
            let p = (a - r.base) / PAGE;
            let inside = a >= from && a < to && a >= r.base && p < r.pages;
            let k = if inside && unnamed(p) {
                crate::vram_home::DESC_MISS
            } else {
                kind
            };
            out.push((a, b, k));
            a = b;
        }
    }
    *ranges = out;
    let mut missed = Vec::new();
    let c = match part {
        Part::Ring => &mut st.ring,
        Part::Static => &mut st.stat,
    };
    st.parity.take(p0, p1, &st.ww, &st.hook, c, &mut missed);
    // What the sync found on the pages answered at this take (confirmed or
    // named late), counted for the confirmed ones.
    if !missed.is_empty() {
        let vas: Vec<usize> = missed.iter().map(|&p| r.va(p)).collect();
        let (records, with, tagged, with_tagged) = changed_on(&vas);
        let (rec, pages, tag, tag_pages) = match part {
            Part::Ring => (
                &MISSED_CHANGED[0],
                &MISSED_CHANGED_PAGES[0],
                &MISSED_TAGGED[0],
                &MISSED_TAGGED_PAGES[0],
            ),
            Part::Static => (
                &MISSED_CHANGED[1],
                &MISSED_CHANGED_PAGES[1],
                &MISSED_TAGGED[1],
                &MISSED_TAGGED_PAGES[1],
            ),
        };
        rec.fetch_add(records, Relaxed);
        pages.fetch_add(with, Relaxed);
        tag.fetch_add(tagged, Relaxed);
        tag_pages.fetch_add(with_tagged, Relaxed);
        let _ = st.samples;
    }
}

/// Logs a missed page: its first nonzero slot's words and how many of its
/// slots hold a view record of ours.
#[allow(dead_code)]
fn sample(part: Part, r: &Region, va: usize) {
    let mut page = [0u8; PAGE];
    let read = crate::descriptor::read_heap_bytes(va, &mut page);
    let part = match part {
        Part::Ring => "ring",
        Part::Static => "static",
    };
    if !read {
        tracing::info!(
            part,
            va = format_args!("{va:#x}"),
            "vk desc-ring-hook: missed page (unreadable)"
        );
        return;
    }
    // Slots are 32 bytes from the heap's own start.
    let skew = (va.wrapping_sub(r.start)) & 31;
    let first = (32 - skew) & 31;
    let mut first_nonzero: Option<(usize, [u32; 8])> = None;
    let mut tagged = 0u32;
    let mut slot = first;
    while slot + 32 <= PAGE {
        let w: [u32; 8] = std::array::from_fn(|k| {
            u32::from_le_bytes(page[slot + 4 * k..slot + 4 * k + 4].try_into().expect("4"))
        });
        if w[0] == crate::descriptor::VIEW_TAG {
            tagged += 1;
        }
        if first_nonzero.is_none() && w.iter().any(|&x| x != 0) {
            first_nonzero = Some(((va + slot - r.start) / 32, w));
        }
        slot += 32;
    }
    match first_nonzero {
        Some((index, w)) => tracing::info!(
            part,
            va = format_args!("{va:#x}"),
            heap_off = format_args!("{:#x}", va.wrapping_sub(r.start)),
            first_nonzero_slot = index,
            words = format_args!("{w:08x?}"),
            tagged_slots = tagged,
            "vk desc-ring-hook: missed page"
        ),
        None => tracing::info!(
            part,
            va = format_args!("{va:#x}"),
            "vk desc-ring-hook: missed page (all zero)"
        ),
    }
}

/// `VERIFY`, the ring part: the descriptor take's ranges of the ring
/// overlap `[from, to)` from `GetWriteWatch`, compared with the hooks'.
pub(crate) fn verify_ring(from: usize, to: usize, ranges: &mut Vec<(usize, usize, u8)>) {
    verify_part(Part::Ring, from, to, ranges);
}

/// `VERIFY`, the static part: the CPU watch's ranges of the heap
/// `[start, end)` outside the ring (`ranges` may hold others: left as
/// they are), compared with the hooks'.
pub(crate) fn verify_static(start: usize, end: usize, ranges: &mut Vec<(usize, usize, u8)>) {
    if !verify_on() || !installed() {
        return;
    }
    let Some(r) = REGION.get() else {
        return;
    };
    if !r.contains(start, end) {
        return;
    }
    // The heap less the ring: before it and after it.
    let parts: [(usize, usize); 2] = match crate::vram_home::vk_ring_bounds() {
        Some((rs, re)) => [(start, end.min(rs)), (start.max(re), end)],
        None => [(start, end), (0, 0)],
    };
    for (f, t) in parts {
        if f >= t {
            continue;
        }
        let (mut inside, mut rest): (Vec<_>, Vec<_>) =
            ranges.drain(..).partition(|&(a, b, _)| a < t && b > f);
        // A range across the edge: its part inside, the rest left.
        let mut keep = Vec::new();
        for e in inside.iter_mut() {
            if e.0 < f {
                keep.push((e.0, f, e.2));
                e.0 = f;
            }
            if e.1 > t {
                keep.push((t, e.1, e.2));
                e.1 = t;
            }
        }
        verify_part(Part::Static, f, t, &mut inside);
        rest.extend(keep);
        rest.extend(inside);
        *ranges = rest;
    }
}

// ---- counters and the line ---------------------------------------------------

/// (These two at every table and every record: kept by the thread, not a locked
/// add each, so the line is up to 255 a thread short.)
static BUILDS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static API_WRITES: AtomicU64 = AtomicU64::new(0);
static ENTRIES: Sharded = Sharded::new();
static OVER_ALLOC: Sharded = Sharded::new();
/// Marks before the heap was placed, and tables outside it.
static EARLY: Sharded = Sharded::new();
static OUTSIDE: Sharded = Sharded::new();
static NOWW_TAKES: Sharded = Sharded::new();
static NOWW_PAGES: Sharded = Sharded::new();
static WW_TAKES: Sharded = Sharded::new();
/// Changed records and pages with any on confirmed missed pages (ring,
/// static).
static MISSED_CHANGED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static MISSED_CHANGED_PAGES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static MISSED_TAGGED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static MISSED_TAGGED_PAGES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Pages synced as `DESC_MISS` (written by the kernel's word, named by no
/// hook at their take; late ones included) and the records changed on them
/// (ring, static).
static UNNAMED_SYNCED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static UNNAMED_CHANGED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static UNNAMED_TAGGED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static UNNAMED_TAGGED_PAGES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The 10 s line (counts since the last).
pub fn line() -> String {
    let (ring, stat) = {
        let mut g = VERIFY_STATE.lock().unwrap_or_else(|e| e.into_inner());
        g.as_mut()
            .map_or((PartCounts::default(), PartCounts::default()), |s| {
                (std::mem::take(&mut s.ring), std::mem::take(&mut s.stat))
            })
    };
    let [b1, b2] = BUILDS.each_ref().map(|n| n.swap(0, Relaxed));
    let (native, native_line) = native::line();
    let b1 = b1 + native;
    let api = API_WRITES.swap(0, Relaxed);
    let cbv_line = cbv::line();
    let common = if cbv_line.is_empty() {
        format!(
            "builder1={b1} builder2={b2} api_writes={api} entries={} over_alloc={} early={} outside={} {}",
            ENTRIES.take(),
            OVER_ALLOC.take(),
            EARLY.take(),
            OUTSIDE.take(),
            native_line,
        )
    } else {
        format!(
            "builder1={b1} builder2={b2} api_writes={api} entries={} over_alloc={} early={} outside={} {} {cbv_line}",
            ENTRIES.take(),
            OVER_ALLOC.take(),
            EARLY.take(),
            OUTSIDE.take(),
            native_line,
        )
    };
    if verify_on() {
        format!(
            "vk desc-ring-hook (10 s): flushes={} hook_pages={} ww_pages={} both={} missed_by_hook={} late={} \
             extra_by_hook={} late_ww={} missed_changed={} missed_changed_pages={} missed_tagged={} missed_tagged_pages={} \
             unnamed_synced={} unnamed_changed={} unnamed_tagged={} unnamed_tagged_pages={} {common} \
             static: flushes={} cpu_pages={} hook_pages={} missed={} late={} extra={} missed_changed={} \
             missed_changed_pages={} missed_tagged={} unnamed_synced={} unnamed_changed={}",
            ring.takes,
            ring.hook,
            ring.ww,
            ring.both,
            ring.missed,
            ring.late,
            ring.extra,
            ring.late_ww,
            MISSED_CHANGED[0].swap(0, Relaxed),
            MISSED_CHANGED_PAGES[0].swap(0, Relaxed),
            MISSED_TAGGED[0].swap(0, Relaxed),
            MISSED_TAGGED_PAGES[0].swap(0, Relaxed),
            UNNAMED_SYNCED[0].swap(0, Relaxed),
            UNNAMED_CHANGED[0].swap(0, Relaxed),
            UNNAMED_TAGGED[0].swap(0, Relaxed),
            UNNAMED_TAGGED_PAGES[0].swap(0, Relaxed),
            stat.takes,
            stat.ww,
            stat.hook,
            stat.missed,
            stat.late,
            stat.extra,
            MISSED_CHANGED[1].swap(0, Relaxed),
            MISSED_CHANGED_PAGES[1].swap(0, Relaxed),
            MISSED_TAGGED[1].swap(0, Relaxed),
            UNNAMED_SYNCED[1].swap(0, Relaxed),
            UNNAMED_CHANGED[1].swap(0, Relaxed),
        )
    } else {
        format!(
            "vk desc-ring-hook (10 s): no_ww_flushes={} no_ww_pages={} ww_flushes={} {common}",
            NOWW_TAKES.take(),
            NOWW_PAGES.take(),
            WW_TAKES.take(),
        )
    }
}

#[cfg(test)]
mod tests;
