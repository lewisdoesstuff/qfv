//! A DXIL vertex, pixel, compute or mesh shader under construction: the module,
//! the `dx.op` declarations it calls, its signatures and bound resources,
//! and the metadata and container that wrap it up (SM 6.6, validator 1.6).

use super::bitcode::{Attr, Md, Module, Ty, V};
use super::container::{self, Binding, Psv, SigElement};

/// Where the shader reads its user data: `b0` in this space.
pub const USER_DATA_SPACE: u32 = 0;
/// Where immediate samplers are bound: `s<n>` in this space.
pub const SAMPLER_SPACE: u32 = 0;
/// Where root CBVs and SRVs are bound: `b<root parameter index>` and
/// `t<root parameter index>` in this space.
pub const ROOT_CBV_SPACE: u32 = 1;

/// The root SRV `t<SLOT_STRIDES>` in [`ROOT_CBV_SPACE`] of a shader that
/// reads buffers through descriptors it picks from the view heap at an
/// index it computes (SM 6.6 dynamic resources): a raw buffer of
/// [`SLOT_STRIDES_COUNT`] dwords the host keeps, dword `i` the bytes per
/// element of the buffer view at heap slot `i` (0: none or not a buffer).
/// The console's descriptor holds that stride and its hardware multiplies
/// the element index by it; the program's code does not say it, and the
/// used-resource list only names what tables hold. A shader that has this
/// root SRV also tells the host that the buffer views of the whole heap
/// must be ready when it runs, not only those its tables name.
pub const SLOT_STRIDES: u8 = 255;
/// Dwords of the [`SLOT_STRIDES`] buffer: heap indices are clamped to it.
pub const SLOT_STRIDES_COUNT: u32 = 1 << 21;
/// Byte offset in the [`SLOT_STRIDES`] buffer of a second table: two dwords per heap slot,
/// the 40-bit title address of the buffer view there (0: none or not a buffer). Console code
/// that picks a buffer descriptor at an index it computes and reads only its address out of
/// it, as a pointer to walk (the shadow-mask trace programs' structures), takes it from here.
pub const SLOT_ADDRESSES_AT: u32 = SLOT_STRIDES_COUNT * 4;
/// Byte offset in the [`SLOT_STRIDES`] buffer of a third table (`VICTORY_SLOT_VIEW=1`,
/// `lower/slot_view.rs`): a dword per title heap slot, the host index of the view there (the
/// host keeps one descriptor per distinct view). Code that picks a view from the heap at an
/// index it computes reads its host index here and uses it for the heap, the strides and the
/// addresses.
pub const SLOT_VIEW_AT: u32 = SLOT_STRIDES_COUNT * 12;
/// Byte offset in the [`SLOT_STRIDES`] buffer of a fifth table (`VICTORY_RECORD_INDEX=1`,
/// `lower/record_index.rs`): a dword per host view index, the generation of the entry it holds
/// now (dword 0 is `u32::MAX`, which no record carries). A record whose generation differs
/// names an entry let go of since. The buffer is [`RECORD_GEN_AT`] + 4 x [`SLOT_STRIDES_COUNT`]
/// bytes with it.
pub const RECORD_GEN_AT: u32 = SLOT_STRIDES_COUNT * 16;
/// Bits of a record's dword 3 that hold the host index (`VICTORY_RECORD_INDEX=1`); the
/// [`RECORD_GEN_BITS`] above them hold the entry's generation. 2^20 is past NVIDIA's cap of
/// 1,000,000 slots in a view heap.
pub const RECORD_INDEX_BITS: u32 = 20;
/// `VICTORY_RECORD_BUFFERS=1` (stage 2a; the format agreed with stage 2b,
/// gpu/stage2b-design.md §6a): a buffer view's record holds the view inline
/// in its upper half: dword 4 the title address of its first byte, bits
/// 0-31; dword 5 bits 32-39, its structure stride above them (bits 8-31, 0
/// for none); dword 6 its bytes; dword 7 [`record_buffer_check`] of dwords
/// 0-2 (dword 3 is the view's host index, stage 2b's). A record is read
/// inline only when dword 0 is ours (`RECORD_VIEW_TAG`) and dword 7 checks.
///
/// Dword 7 of a buffer view's record for the lower half `d0`-`d2`: a 32-bit
/// hash of them (murmur3's finalizer), so that an upper half the title's
/// 16-byte copies did not move with its lower half (run 784: ~4.7k records
/// a frame), or a console descriptor the title placed over one of ours,
/// reads at its slot, not as another view's bytes. (It was a 16-bit hash
/// under a "vB" tag until runs 798/803/806: with ~40 such records a frame,
/// one passed every couple of minutes and a compute program read a stale
/// view's bytes and hung, ef154ebc9e03d1b1.) The translator emits the same
/// arithmetic (`lower/raw_cbv.rs`).
pub fn record_buffer_check(d0: u32, d1: u32, d2: u32) -> u32 {
    let h = d0
        .wrapping_add(d1.wrapping_mul(0x9E37_79B1))
        .wrapping_add(d2.wrapping_mul(0x85EB_CA77));
    let h = (h ^ (h >> 16)).wrapping_mul(0x85EB_CA6B);
    let h = (h ^ (h >> 13)).wrapping_mul(0xC2B2_AE35);
    h ^ (h >> 16)
}
/// `VICTORY_RECORD_BUFFERS=1`: windows of title memory start every
/// 2^this bytes of their buffer (the C4 table's, or VRAM home's arena's) and
/// are [`RECORD_WINDOW_BYTES`] long, so a view of at most 2^this bytes lies
/// whole in the window it starts in.
pub const RECORD_WINDOW_STEP_LOG2: u32 = 28;
/// `VICTORY_RECORD_BUFFERS=1`: whether translated shaders read the buffer
/// view whose record (at title slot `slot`) is `words` through a window,
/// with the windows' eight strides dwords `cfg` (`RECORD_WINDOWS_AT`: table
/// run, home run, home first and end page; `RECORD_WINDOWS_AT - 32`: ring
/// run, ring first and end page, first dynamic slot). Where not, they read
/// the view at its slot, which the host then makes. A table window also
/// needs the view's first and last 64 KiB pages held in the C4 table
/// (`held(first, last)`: the bitmap the shader reads at the slot before
/// the table's run). The same rules as `lower/raw_cbv.rs`'s
/// `record_buffer_here`; keep them together.
pub fn record_buffer_windowed(
    words: [u32; 8],
    slot: u32,
    cfg: [u32; 8],
    held: &dyn Fn(u32, u32) -> bool,
) -> bool {
    matches!(
        record_buffer_route(words, slot, cfg, held),
        RecordRoute::Window { .. }
    )
}

/// How a translated shader reads a table buffer by its record
/// ([`record_buffer_windowed`]): through a window (of the C4 table, or of
/// an arena), or at its slot, for this reason.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordRoute {
    /// Through a window; `table`: one of the C4 table's.
    Window { table: bool },
    /// A table in the host's dynamic slots.
    Dynamic,
    /// The upper half fails its check.
    CheckFailed,
    /// No window holds the address (above 2^37, not an arena's).
    NoWindow,
    /// Not whole in the window it starts in.
    NotWhole,
    /// In the C4 table's range, but its first or last page is not held there.
    NotHeld,
}

/// The first and last 64 KiB title pages of the buffer view a record names
/// (its first page for no bytes).
pub fn record_buffer_pages(words: [u32; 8]) -> (u32, u32) {
    let (lo, hi, size) = (words[4], words[5] & 0xFF, words[6]);
    let page = hi << 16 | lo >> 16;
    let span = (lo & 0xFFFF).wrapping_add(size).max(1);
    (page, page.wrapping_add((span - 1) >> 16))
}

/// See [`record_buffer_windowed`].
pub fn record_buffer_route(
    words: [u32; 8],
    slot: u32,
    cfg: [u32; 8],
    held: &dyn Fn(u32, u32) -> bool,
) -> RecordRoute {
    let [_, _, home_lo, home_end, _, ring_lo, ring_end, dynamic_from] = cfg;
    if dynamic_from != 0 && slot >= dynamic_from {
        return RecordRoute::Dynamic;
    }
    if words[0] != super::RECORD_VIEW_TAG
        || words[7] != record_buffer_check(words[0], words[1], words[2])
    {
        return RecordRoute::CheckFailed;
    }
    let (lo, hi, size) = (words[4], words[5] & 0xFF, words[6]);
    let (title_page, last_page) = record_buffer_pages(words);
    let page = hi << 16 | lo >> 16;
    let home = (home_lo..home_end).contains(&page);
    let ring = !home && (ring_lo..ring_end).contains(&page);
    let from = if home {
        home_lo
    } else if ring {
        ring_lo
    } else {
        0
    };
    let page = page - from;
    let w = page >> (RECORD_WINDOW_STEP_LOG2 - 16);
    let base = (page & ((1 << (RECORD_WINDOW_STEP_LOG2 - 16)) - 1)) << 16 | (lo & 0xFFFF);
    // As the shader: the window's bytes (a C4 part's last two are short;
    // home's are taken short at the same places), a base past them outside.
    let whole = record_window_bytes(w)
        .checked_sub(base)
        .is_some_and(|room| size <= room);
    if !home && !ring && w >= RECORD_WINDOWS_TABLE {
        RecordRoute::NoWindow
    } else if !whole {
        RecordRoute::NotWhole
    } else if home || ring {
        RecordRoute::Window { table: false }
    } else if !held(title_page, last_page) {
        RecordRoute::NotHeld
    } else {
        RecordRoute::Window { table: true }
    }
}

/// The bytes of a window: a raw view holds at most 2^27 dwords.
pub const RECORD_WINDOW_BYTES: u32 = 1 << 29;
/// The windows over the C4 table (2^37 bytes, one every 2^28).
pub const RECORD_WINDOWS_TABLE: u32 = 1 << (37 - RECORD_WINDOW_STEP_LOG2);
/// The C4 table's windows in each of its parts (reserved buffers of 4 GiB:
/// window `w` is in part `w / this`).
pub const RECORD_WINDOWS_PER_PART: u32 = 1 << (32 - RECORD_WINDOW_STEP_LOG2);
/// Bytes short of its part's byte 2^32 that a part's last windows end: a
/// buffer view cannot end past byte 2^32 of its resource (the debug layer
/// refuses CreateShaderResourceView, and the device is removed).
pub const RECORD_WINDOW_END_SLACK: u32 = 64;
/// The bytes of window `w` (of the C4 table's, or VRAM home's): 2^29, but
/// for a part's last two, which end [`RECORD_WINDOW_END_SLACK`] short of the
/// part's 4 GiB (2^29 - 64 and 2^28 - 64). A view is whole in its window
/// when its first byte's place there plus its bytes is at most this. Home's
/// windows are taken as short at the same places (home's arena is below
/// 3.5 GiB: none are).
pub const fn record_window_bytes(w: u32) -> u32 {
    let i = w % RECORD_WINDOWS_PER_PART;
    let to_end = ((RECORD_WINDOWS_PER_PART - i) as u64) << RECORD_WINDOW_STEP_LOG2;
    let short = to_end - RECORD_WINDOW_END_SLACK as u64;
    if short < RECORD_WINDOW_BYTES as u64 {
        short as u32
    } else {
        RECORD_WINDOW_BYTES
    }
}
/// Byte offset in the [`SLOT_STRIDES`] buffer of four dwords
/// (`VICTORY_RECORD_BUFFERS=1`): the view heap slot of the C4 table's first
/// window, that of the home arena's first window, and the arena's first and
/// end 64 KiB title pages. Four dwords of the generation table below its
/// last, which no view index reaches.
pub const RECORD_WINDOWS_AT: u32 = RECORD_VIEW_BASE_AT - 16;
/// Byte offset in the [`SLOT_STRIDES`] buffer of the dword holding the view
/// heap slot of stage 2b's entries (`VICTORY_RECORD_TEXTURES=1`, with
/// `VICTORY_RECORD_BUFFERS=1`; gpu/stage2b-design.md §12): a texture view's
/// record holds its entry's index in dword 3, read at this base plus the
/// index. Indices below [`RECORD_TEXTURE_NULLS`] are null views: index `d`
/// one of D3D12 SRV dimension `d` (1 a buffer, 2-10 the textures), so a
/// record with dword 3 zero is read at the base plus the site's dimension.
pub const RECORD_TEXTURES_AT: u32 = RECORD_WINDOWS_AT - 16;
/// Stage 2b's null entries ([`RECORD_TEXTURES_AT`]): the first index given
/// to a view.
pub const RECORD_TEXTURE_NULLS: u32 = 16;
/// `VICTORY_RECORD_ROOTS=1` (review3 step 4, slice A's shaders): views of the
/// view list (record kind 0) below this index have a host slot of their own,
/// at [`RECORD_VIEW_BASE_AT`]'s base plus the index, live while the dword at
/// [`RECORD_GEN_AT`] + 4 x index equals the record's dword 2.
pub const RECORD_VIEW_SLOTS: u32 = 1 << 16;
/// Byte offset in the [`SLOT_STRIDES`] buffer of the dword holding the host
/// slot of view list index 0 (`VICTORY_RECORD_ROOTS=1`): the last dword of the
/// generation table, which the view list never reaches.
pub const RECORD_VIEW_BASE_AT: u32 = RECORD_GEN_AT + 4 * ((1 << 21) - 1);
/// `VICTORY_RECORD_ROOTS=1`: the per-draw parameters of the root views a table
/// becomes (root SRV `t248`): dword k the 16-byte rows root CBV
/// [`ROOT_CBV0`] + k starts early by, dword 16 + j the bytes of root SRV
/// [`ROOT_SRV0`] + j (reads at or past them give 0), dword 32 + k the bytes
/// of root CBV k's view (from where the view starts, not the root CBV's
/// aligned address; reads at or past them give 0, as the console's
/// descriptor bounds them and a sized host view does).
pub const SLOT_ROOT_PARAMS: u8 = 248;
/// The first of the 16 root CBVs a table's constant buffers become (slice K).
pub const ROOT_CBV0: u8 = 224;
/// The first of the 16 root SRVs a table's buffers read untyped become
/// (slice P).
pub const ROOT_SRV0: u8 = 224;
/// The dwords of [`SLOT_ROOT_PARAMS`].
pub const ROOT_PARAMS_DWORDS: u32 = 48;
/// Bits of a record's generation: generations go 1..2^12 and round (0 is never given).
pub const RECORD_GEN_BITS: u32 = 32 - RECORD_INDEX_BITS;
/// The root SRV `t<SLOT_RECORDS>` in [`ROOT_CBV_SPACE`] (`VICTORY_RECORD_INDEX=1`): a card copy
/// of the bound view heap's 32-byte records, by title slot, whose dword 3 holds the host index
/// and generation of the entry the record names ([`RECORD_INDEX_BITS`];
/// `lower/record_index.rs`): the heap's title memory on the card (`c4push::gpu_va`).
pub const SLOT_RECORDS: u8 = 251;

/// `VICTORY_VK_BINDLESS_VIEWS=1` (T3.1, vk/STRUCTURAL-REWRITES-PLAN-2026-12-08.md §4;
/// `lower/bindless.rs`): the vk host's view table. A view the code picks from the view heap or
/// reads through a table is found by the title's 32-byte record at its slot (root SRV
/// [`SLOT_RECORDS`], the card copy of the heap's ring) and, for a record of a table entry
/// (kind 0), by entry `i` of the view table, not by the slot. The view table lives in the
/// existing set-0 descriptor buffer (two banks per entry) and the existing [`SLOT_STRIDES`]
/// buffer (a 16-byte record per entry). `victory-vk`'s `desc/view_table.rs` mirrors these
/// constants and pins them with `const` asserts.
///
/// The first set-0 descriptor of the view table: bank `b` of entry `i` is descriptor
/// `VT_DESC_BASE + 2 * i + b`. Past the title's slots, the null slot and the memory path's run
/// of copy views (`victory_vk::desc::HOST_VIEW_SLOTS` = 1,245,184 + 4,096; the plan's
/// 1,245,440 lay inside that run, W3 12-08).
pub const VT_DESC_BASE: u32 = 1_249_280;
/// Entries of the view table (3 x 2^18). A record naming an entry at or past it is read at its
/// slot, as before (the host's sync keeps translating it; `vt_over`).
pub const VT_CAP: u32 = 786_432;
/// One past the view table's last descriptor: with the view table on, the view index clamp
/// (`set_view_heap_limit`'s null slot otherwise) is `VT_DESC_END - 1`.
pub const VT_DESC_END: u32 = VT_DESC_BASE + 2 * VT_CAP;
/// Byte offset in the [`SLOT_STRIDES`] buffer of the view table's records, [`VT_REC_BYTES`] a
/// entry: `[genbank, stride, addr_lo, addr_hi]`. `genbank` is the entry's generation (bits
/// 0-29, [`GEN_MASK`]; 0: free) with the active bank in bit [`VT_BANK_SHIFT`]; `stride` and
/// `addr` (the 40-bit title address of a buffer view) are the fields the per-slot tables at 0
/// and [`SLOT_ADDRESSES_AT`] hold for a slot. After vk's per-slot tables (24 MiB). The D3D12
/// host's [`SLOT_VIEW_AT`] and [`RECORD_GEN_AT`] tables lie in the same bytes: their switches
/// (`VICTORY_SLOT_VIEW`, `VICTORY_RECORD_INDEX`, `VICTORY_RECORD_VIEWS`) are never on with
/// this one.
pub const VT_REC_AT: u32 = 24 << 20;
/// Bytes of a view table record ([`VT_REC_AT`]).
pub const VT_REC_BYTES: u32 = 16;
/// Byte offset in a view table record of its `stride` dword.
pub const VT_REC_STRIDE: u32 = 4;
/// Byte offset in a view table record of its `addr_lo`, `addr_hi` dwords.
pub const VT_REC_ADDR: u32 = 8;
/// Bytes of the [`SLOT_STRIDES`] buffer with the view table's records (36 MiB).
pub const VT_STRIDES_BYTES: u32 = VT_REC_AT + VT_REC_BYTES * VT_CAP;
/// A title record's generation (dword 2 below its kind) and a view table record's (`genbank`
/// below its bank bit).
pub const GEN_MASK: u32 = 0x3FFF_FFFF;
/// The bit of a view table record's `genbank` that holds its active bank.
pub const VT_BANK_SHIFT: u32 = 31;
/// A title record's kind: dword 2 shifted right by this (0 a table entry, 1 `CONSTANT`, 2
/// `PLACED`; `victory-gpu` `descriptor.rs` `KIND_SHIFT`).
pub const RECORD_KIND_SHIFT: u32 = 30;
/// `VICTORY_VK_BINDLESS_VERIFY=1`: the first dword of the counters in the root UAV
/// [`super::SLOT_RECORD_VERIFY`] (past what the D3D12 host's verify switches use there):
/// [`BINDLESS_VERIFY_COPIES`] copies of [`BINDLESS_VERIFY_CLASSES`] dwords, copy `slot % 32`
/// taking a read at title slot `slot` (fewer lanes on one address). Dword
/// `BINDLESS_VERIFY_AT + 8 * copy + class` counts the reads of class `class` (a
/// [`BindlessVerify`] as `u32`); the host sums the copies.
pub const BINDLESS_VERIFY_AT: u32 = 1792;
/// See [`BINDLESS_VERIFY_AT`].
pub const BINDLESS_VERIFY_CLASSES: u32 = 8;
/// See [`BINDLESS_VERIFY_AT`].
pub const BINDLESS_VERIFY_COPIES: u32 = 32;

/// How a view at a title slot is found with the view table on (`lower/bindless.rs` emits the
/// same rules; keep them together).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BindlessRoute {
    /// Through the view table: entry `entry`, bank `bank` (descriptor
    /// `VT_DESC_BASE + 2 * entry + bank`; its stride and address in its record).
    Table { entry: u32, bank: u32 },
    /// A table entry's record whose entry the view table no longer holds at its generation:
    /// the null slot, as the host's sync makes it for a dead record.
    Null,
    /// The slot heap at the slot, as without the switch (a constant or placed record, one not
    /// ours, an entry at or past [`VT_CAP`], a slot past the title's heap).
    Slot,
}

/// Whether the title record whose dwords 0-2 are `rec`, at a slot inside the title's heap, is
/// the view table's: our tag, kind 0 with a non-zero generation, an entry below [`VT_CAP`].
/// The vk host's heap sync skips exactly these with the switch on (Phase 1); shaders read them
/// through the table.
pub const fn vt_record(rec: [u32; 3]) -> bool {
    rec[0] == super::RECORD_VIEW_TAG && rec[2].wrapping_sub(1) < GEN_MASK && rec[1] < VT_CAP
}

/// The route of the view whose record is `rec` at title slot `slot`, `genbank` being dword 0 of
/// view table record `min(rec[1], VT_CAP - 1)`; `null_slot` is the view heap's null slot (the
/// first slot past the title's).
pub const fn bindless_route(
    slot: u32,
    rec: [u32; 3],
    genbank: u32,
    null_slot: u32,
) -> BindlessRoute {
    if slot >= null_slot || !vt_record(rec) {
        BindlessRoute::Slot
    } else if genbank & GEN_MASK == rec[2] {
        BindlessRoute::Table {
            entry: rec[1],
            bank: genbank >> VT_BANK_SHIFT,
        }
    } else {
        BindlessRoute::Null
    }
}

/// The view heap index a shader reads the view at title slot `slot` at ([`bindless_route`]):
/// the slot (at most the null slot) when not the table's.
pub const fn bindless_index(slot: u32, rec: [u32; 3], genbank: u32, null_slot: u32) -> u32 {
    match bindless_route(slot, rec, genbank, null_slot) {
        BindlessRoute::Table { entry, bank } => VT_DESC_BASE + 2 * entry + bank,
        BindlessRoute::Null => null_slot,
        BindlessRoute::Slot => {
            if slot < null_slot {
                slot
            } else {
                null_slot
            }
        }
    }
}

/// The byte in the [`SLOT_STRIDES`] buffer of field `field` ([`VT_REC_STRIDE`] or
/// [`VT_REC_ADDR`]) of the view at heap index `index`: the view table record's for a view
/// table descriptor, else `slot_byte` (the per-slot table's, as without the switch).
pub const fn bindless_table_byte(index: u32, slot_byte: u32, field: u32) -> u32 {
    if index >= VT_DESC_BASE {
        let entry = (index - VT_DESC_BASE) >> 1;
        let entry = if entry < VT_CAP { entry } else { VT_CAP - 1 };
        VT_REC_AT + VT_REC_BYTES * entry + field
    } else {
        slot_byte
    }
}

/// `VICTORY_VK_BINDLESS_VERIFY=1`: the class of one read, from the record, the view table
/// record and the slot's own stride and address (the per-slot tables the host's sync keeps;
/// the picture is the slot's). Only buffer views carry an address there: a texture's reads
/// count as [`BindlessVerify::Unchecked`] or [`BindlessVerify::Dead`]
/// (`VICTORY_VK_BINDLESS_CHECK` on the host compares descriptor bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum BindlessVerify {
    /// Through the table, and the slot holds a buffer view of the same stride and address.
    Ok = 0,
    /// Through the table, but the slot's stride or address differs (the gate: 0).
    Wrong = 1,
    /// Not through the table (its entry is dead or another generation's), but the slot holds a
    /// buffer view (the gate: 0).
    Missed = 2,
    /// A table entry's record whose entry holds another generation now (a stale record), the
    /// slot holding no buffer view.
    Stale = 3,
    /// Not the table's: a constant or placed record, one not ours, a slot past the heap.
    Other = 4,
    /// A table entry's record naming an entry at or past [`VT_CAP`].
    Over = 5,
    /// A table entry's record whose entry is free, the slot holding no buffer view.
    Dead = 6,
    /// Through the table, neither the slot nor the table holding an address (a texture or
    /// null view: not compared on the card).
    Unchecked = 7,
}

/// See [`BindlessVerify`]: `vt` is view table record `min(rec[1], VT_CAP - 1)`, `stride` and
/// `addr` the slot's (at `min(slot, SLOT_STRIDES_COUNT - 1)`).
pub const fn bindless_verify(
    slot: u32,
    rec: [u32; 3],
    vt: [u32; 4],
    stride: u32,
    addr: [u32; 2],
    null_slot: u32,
) -> BindlessVerify {
    let mine =
        slot < null_slot && rec[0] == super::RECORD_VIEW_TAG && rec[2].wrapping_sub(1) < GEN_MASK;
    if !mine {
        return BindlessVerify::Other;
    }
    if rec[1] >= VT_CAP {
        return BindlessVerify::Over;
    }
    let has = addr[0] | addr[1] != 0;
    if vt[0] & GEN_MASK == rec[2] {
        if stride != vt[1] || addr[0] != vt[2] || addr[1] != vt[3] {
            BindlessVerify::Wrong
        } else if has {
            BindlessVerify::Ok
        } else {
            BindlessVerify::Unchecked
        }
    } else if has {
        BindlessVerify::Missed
    } else if vt[0] & GEN_MASK != 0 {
        BindlessVerify::Stale
    } else {
        BindlessVerify::Dead
    }
}

/// The index [`Shader::heap_handle`] clamps view indices to, for the view limit `limit` (0:
/// none): with views read through the view table (`live`), its last descriptor, which lies
/// past the null slot (`lower/bindless.rs` clamps the slots it gives itself to the null slot).
pub(crate) const fn view_index_clamp(limit: u32, live: bool) -> u32 {
    if limit != 0 && live {
        VT_DESC_END - 1
    } else {
        limit
    }
}

/// Title memory by address (`resource::MEMORY`): console code reads and
/// writes through raw 40-bit addresses it takes from root constants,
/// descriptors and other memory (the ray-tracing structure builder and the
/// programs that walk its structures). The host keeps copies of the title
/// memory shaders use; a shader with such an access finds the copy by the
/// address:
///
/// - the root SRV `t<SLOT_MEMORY>` in [`ROOT_CBV_SPACE`] is a directory of
///   [`MEMORY_PAGES`] entries of two dwords, one per 64 KiB of title
///   address space: the number of the host copy holding that page (0: none
///   yet) and the page's byte offset in that copy;
/// - copy `n` is the raw buffer view at view-heap slot `base + n`, `base`
///   the user-data dword of kind [`USER_MEMORY_BASE`]; slot `base` itself
///   reads zeros and drops writes;
/// - the root UAV `u<SLOT_FAULTS>` takes the page numbers of accesses that
///   found no copy ([`MEMORY_FAULTS`] dwords, dword 0 a sink), which the
///   host reads afterwards to make those copies for the frames to come.
pub const SLOT_MEMORY: u8 = 254;
/// See [`SLOT_MEMORY`].
pub const SLOT_FAULTS: u8 = 253;
/// First root SRV `t<n>` in [`ROOT_CBV_SPACE`] of the hardware ray-tracing
/// acceleration structures (`VICTORY_HW_RT=1` / `VICTORY_VK_HW_RT=1`,
/// `rayquery.rs`): a console traversal loop lifted to a DXR 1.1 `RayQuery`
/// reads its top-level structure through a root
/// `RaytracingAccelerationStructure` SRV here, which the host binds to the
/// host structure it built for the console one the title's descriptor names.
/// Twelve slots, `t230..=t241` (`victory-gpu` `vkrt::SLOT_TLAS_BASE` too).
/// They overlap [`ROOT_SRV0`]`+6..+15` (slice P): a program that has both
/// is lowered without lifting (`lower.rs`).
/// (Ported from sandbar hwrt-direct 1f07fbe34; Leslie-d-a/VIctory-NVIDIA-HWRT
/// 570a7f7c; original by dakisback2/VIctory-Nvidia-Linux 85b0b11b, which used
/// `t240..=t251`.)
pub const SLOT_TLAS_BASE: u8 = 230;
/// Last root SRV slot of [`SLOT_TLAS_BASE`]'s range.
pub const SLOT_TLAS_MAX: u8 = 241;
/// Entries of the [`SLOT_MEMORY`] directory: title addresses below 128 GiB.
pub const MEMORY_PAGES: u32 = 1 << 21;
/// Dwords of the [`SLOT_FAULTS`] buffer.
pub const MEMORY_FAULTS: u32 = 4096;
/// `RootType::Other` code of a user-data dword the host computes: the view
/// heap slot of the memory copies' views ([`SLOT_MEMORY`]).
pub const USER_MEMORY_BASE: u32 = 0x100;
/// `RootType::Other` code of a user-data dword the host computes: the low
/// 32 bits of the title address of the buffer view at dword `dword` of the
/// descriptor table of root parameter `slot`; [`USER_VIEW_ADDRESS`] + 1:
/// its bits from 32 up. (Console code reads the address out of a buffer
/// descriptor and uses it as a pointer.)
pub const USER_VIEW_ADDRESS: u32 = 0x101;
/// `RootType::Other` code of a user-data dword the host computes: the
/// bytes (0 to 15) by which the raw view the host binds for the root view
/// of root parameter `slot` begins before the title's address. A raw view
/// begins on 16 bytes of its host buffer; the console's root views begin
/// anywhere (the structure builder's counters sit at addresses ending in
/// 4 and c). The shader adds the dword to every byte offset through that
/// view. Asked for every root UAV, and for the root SRVs of programs with
/// a spilled user-data table.
pub const USER_VIEW_BIAS: u32 = 0x103;
/// `RootType::Other` code of a user-data dword the host computes: the first
/// group, in x, of the part of an indirect dispatch that runs (0 for a
/// direct dispatch). The program adds it to its group id x
/// (`group_base.rs`).
pub const USER_GROUP_BASE: u32 = 0x104;

/// `ShaderFlags` bits (metadata) and their `SFI0` feature bits.
pub(crate) mod flags {
    /// ForceEarlyDepthStencil (`[earlydepthstencil]`); the direct SPIR-V emitter's
    /// `ExecutionMode EarlyFragmentTests` (`super::super::early_depth`). No `SFI0` bit.
    pub const EARLY_DEPTH_STENCIL: u64 = 1 << 3;
    pub const RAW_BUFFERS: u64 = 1 << 4;
    pub const DOUBLES: u64 = 1 << 2;
    pub const STENCIL_REF: u64 = 1 << 11;
    pub const TYPED_UAV_LOADS: u64 = 1 << 13;
    pub const WAVE_OPS: u64 = 1 << 19;
    pub const BARYCENTRICS: u64 = 1 << 22;
    pub const INT64: u64 = 1 << 20;
    /// DXR 1.1 inline ray tracing (`RayQuery`), `ShaderFlags` bit 25 (`SFI0` `0x10_0000`).
    pub const RAYTRACING_TIER_1_1: u64 = 1 << 25;
    pub const ATOMIC_TYPED64: u64 = 1 << 27;
    pub const ATOMIC_HEAP64: u64 = 1 << 32;
    pub const RESOURCE_HEAP: u64 = 1 << 30;
    pub const SAMPLER_HEAP: u64 = 1 << 31;
}

/// DXIL `dx.op.rayQuery_*` opcodes (SM 6.5/6.6, DXR 1.1).
/// (Ported from Leslie-d-a/VIctory-NVIDIA-HWRT 570a7f7c; original by dakisback2 85b0b11b.)
#[allow(dead_code)]
pub(crate) mod rq_op {
    pub const ALLOCATE: u32 = 178;
    pub const TRACE_INLINE: u32 = 179;
    pub const PROCEED: u32 = 180;
    pub const ABORT: u32 = 181;
    pub const COMMIT_NON_OPAQUE_TRIANGLE: u32 = 182;
    pub const COMMITTED_STATUS: u32 = 184;
    pub const CANDIDATE_TYPE: u32 = 185;
    // (DXIL's order, dxcompiler's opcode table: candidate object-to-world,
    // candidate world-to-object, committed object-to-world, committed
    // world-to-object. sandbar 1f07fbe34 had 187 and 188 swapped, so its
    // committed object-to-world row read the candidate world-to-object one.)
    pub const CANDIDATE_OBJ_TO_WORLD_3X4: u32 = 186;
    pub const CANDIDATE_WORLD_TO_OBJ_3X4: u32 = 187;
    pub const COMMITTED_OBJ_TO_WORLD_3X4: u32 = 188;
    pub const COMMITTED_WORLD_TO_OBJ_3X4: u32 = 189;
    pub const CANDIDATE_TRIANGLE_FRONT_FACE: u32 = 191;
    pub const COMMITTED_TRIANGLE_FRONT_FACE: u32 = 192;
    pub const CANDIDATE_TRIANGLE_BARYCENTRICS: u32 = 193;
    pub const COMMITTED_TRIANGLE_BARYCENTRICS: u32 = 194;
    pub const RAY_FLAGS: u32 = 195;
    pub const WORLD_RAY_ORIGIN: u32 = 196;
    pub const WORLD_RAY_DIR: u32 = 197;
    pub const RAY_T_MIN: u32 = 198;
    pub const CANDIDATE_TRIANGLE_RAY_T: u32 = 199;
    pub const COMMITTED_RAY_T: u32 = 200;
    pub const CANDIDATE_INSTANCE_INDEX: u32 = 201;
    pub const CANDIDATE_INSTANCE_ID: u32 = 202;
    pub const CANDIDATE_GEOMETRY_INDEX: u32 = 203;
    pub const CANDIDATE_PRIMITIVE_INDEX: u32 = 204;
    pub const CANDIDATE_OBJECT_RAY_ORIGIN: u32 = 205;
    pub const CANDIDATE_OBJECT_RAY_DIR: u32 = 206;
    pub const COMMITTED_INSTANCE_INDEX: u32 = 207;
    pub const COMMITTED_INSTANCE_ID: u32 = 208;
    pub const COMMITTED_GEOMETRY_INDEX: u32 = 209;
    pub const COMMITTED_PRIMITIVE_INDEX: u32 = 210;
    pub const COMMITTED_OBJECT_RAY_ORIGIN: u32 = 211;
    pub const COMMITTED_OBJECT_RAY_DIR: u32 = 212;
    pub const CANDIDATE_INSTANCE_CONTRIBUTION: u32 = 214;
    pub const COMMITTED_INSTANCE_CONTRIBUTION: u32 = 215;
}

#[derive(Clone)]
pub(crate) struct Types {
    pub void: Ty,
    pub i1: Ty,
    pub i32: Ty,
    pub f32: Ty,
    pub handle: Ty,
    pub props: Ty,
    pub bind: Ty,
    pub cbuf_ret: Ty,
    pub res_ret: Ty,
}

/// What a mesh shader declares beyond its thread-group size.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Mesh {
    pub max_vertices: u32,
    pub max_primitives: u32,
    /// 1 lines, 2 triangles.
    pub topology: u8,
}

/// What a geometry shader declares (`GSState`, `PSV0`): its one output
/// stream is stream 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Geometry {
    /// DXIL input primitive: 1 points, 2 lines, 3 triangles, 6 lines with
    /// adjacency, 7 triangles with adjacency.
    pub input: u32,
    /// Output topology: 1 points, 3 line strips, 5 triangle strips.
    pub topology: u32,
    /// The most vertices one run emits.
    pub max_vertices: u32,
    /// Runs per input primitive (`[instance(n)]`).
    pub instances: u32,
}

impl Geometry {
    /// Triangles in, triangle strips out, one run per primitive.
    pub fn triangles(max_vertices: u32) -> Self {
        Geometry {
            input: 3,
            topology: 5,
            max_vertices,
            instances: 1,
        }
    }

    /// The vertices of one input primitive.
    pub fn input_vertices(&self) -> u32 {
        match self.input {
            1 => 1,
            2 => 2,
            6 => 4,
            7 => 6,
            _ => 3,
        }
    }
}

/// The null slot every host view heap keeps at its end (0: no limit). Shaders translated while
/// it is set read that slot for any view index at or past it. A read past a heap's end is
/// undefined: a host that caps its heap (NVIDIA at 1 000 000 views; a retail game's heap is
/// larger) hung its GPU (GPU-based validation: "descriptor heap index out of bounds"), and AMD
/// RDNA3 took a page fault and removed the device.
static VIEW_LIMIT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// See [`VIEW_LIMIT`]: `null_slot` is the last slot of the host's view heap, kept null.
pub fn set_view_heap_limit(null_slot: u32) {
    VIEW_LIMIT.store(null_slot, std::sync::atomic::Ordering::Relaxed);
}

/// See [`VIEW_LIMIT`]: the null slot shaders translated now clamp view indices to (0: none).
pub fn view_heap_limit() -> u32 {
    #[cfg(test)]
    if let Some((null_slot, _)) = VIEW_LIMITS_HERE.get() {
        return null_slot;
    }
    VIEW_LIMIT.load(std::sync::atomic::Ordering::Relaxed)
}

/// vk's memory path (vk-lead 12-03): the views of title memory by address
/// ([`SLOT_MEMORY`]'s copies) lie in a run of host slots *past* the null slot
/// title view indices are clamped to, so their handles are clamped to the
/// run's last slot instead (0: the view limit, as before; the D3D12 host
/// keeps its run inside the heap).
static MEMORY_VIEW_LIMIT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// See [`MEMORY_VIEW_LIMIT`]: the last slot of the run of memory views.
pub fn set_memory_view_limit(last_slot: u32) {
    MEMORY_VIEW_LIMIT.store(last_slot, std::sync::atomic::Ordering::Relaxed);
}

/// See [`MEMORY_VIEW_LIMIT`] (0: none set).
pub fn memory_view_limit() -> u32 {
    #[cfg(test)]
    if let Some((_, last_slot)) = VIEW_LIMITS_HERE.get() {
        return last_slot;
    }
    MEMORY_VIEW_LIMIT.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
thread_local! {
    /// For a test's thread alone: [`view_heap_limit`] and [`memory_view_limit`].
    pub(crate) static VIEW_LIMITS_HERE: std::cell::Cell<Option<(u32, u32)>> = const { std::cell::Cell::new(None) };
    /// For a test's thread alone: [`constants_mode`].
    pub(crate) static CONSTANTS_RAW_HERE: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

/// Renderer port 5 (`VICTORY_PORT_CBV=1`; off by default; from upstream 3920dc26, made for
/// this tree's fresh tables): a constant buffer a descriptor table names is read as raw bytes,
/// through a raw view the host makes in that table's slot in place of a constant buffer view.
/// A raw view starts on 16 bytes, a constant buffer view on 256, so the host can give the card
/// the title's bytes where they lie in its copy instead of filling a copy of them at every
/// submission. Root constant buffers and those picked from the heap stay constant buffers.
/// Part of the translation (`TRANSLATION_SWITCHES`).
pub fn constants_raw() -> bool {
    constants_mode() == 1
}

/// `VICTORY_PORT_CBV=aligned`: a table's constant buffer stays a constant buffer read (NVIDIA's
/// constant cache; run 339 had the raw reads cost ~9 ms of card time a frame), and the host
/// makes its view on 256 bytes below the title's address. The shader adds the 16-byte rows it
/// starts early by, from the root SRV `t<SLOT_CBV_ROWS>` ([`SLOT_CBV_ROWS`]) at the slot's
/// heap index. Part of the translation (`TRANSLATION_SWITCHES`).
pub fn constants_aligned() -> bool {
    constants_mode() == 2
}

/// `VICTORY_PORT_CBV`: 0 off, 1 (`1`) raw, 2 (`aligned`).
pub fn constants_mode() -> u8 {
    #[cfg(test)]
    if let Some(mode) = CONSTANTS_RAW_HERE.get() {
        return mode;
    }
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(
        || match std::env::var("VICTORY_PORT_CBV").as_deref().map(str::trim) {
            Ok("1") => 1,
            Ok("aligned") => 2,
            _ => 0,
        },
    )
}

/// The root SRV `t<SLOT_CBV_ROWS>` in [`ROOT_CBV_SPACE`] (`VICTORY_PORT_CBV=aligned`,
/// [`constants_aligned`]): [`SLOT_CBV_ROWS_COUNT`] dwords the host keeps, dword `i` the 16-byte
/// rows the constant buffer view in view-heap slot `i` starts before the title's bytes (0 for
/// every other slot).
pub const SLOT_CBV_ROWS: u8 = 252;
/// `VICTORY_PORT_CBV=aligned`: constant buffer reads translated since the start whose
/// descriptor may be a table's but has a source with no view-heap index, so they read without
/// the rows ([`constants_aligned`]; the host's port line says it).
pub static CBV_ROWS_MISSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Dwords of the [`SLOT_CBV_ROWS`] buffer: heap indices are clamped to it.
pub const SLOT_CBV_ROWS_COUNT: u32 = 1 << 21;

#[derive(Clone)]
pub(crate) struct Shader {
    pub m: Module,
    pub t: Types,
    pub pixel: bool,
    pub inputs: Vec<SigElement>,
    pub outputs: Vec<SigElement>,
    /// A mesh shader's per-primitive outputs.
    pub prims: Vec<SigElement>,
    /// A mesh shader (`threads` is its thread-group size).
    pub mesh: Option<Mesh>,
    /// A geometry shader (the rectangle stage, `rect.rs`, or a title's merged
    /// geometry stage); `pixel` is false.
    pub geometry: Option<Geometry>,
    /// Dwords of user data the shader reads (0: no user-data buffer).
    pub user_data: u32,
    /// Immediate samplers, bound as `s0..` in [`SAMPLER_SPACE`].
    pub samplers: u32,
    /// Bit n: immediate sampler n is a comparison sampler.
    pub cmp_samplers: u64,
    /// Root CBVs read, by root parameter index, with their handles.
    pub root_cbvs: Vec<(u8, V)>,
    /// Root SRVs (raw buffers) read, likewise.
    pub root_srvs: Vec<(u8, V)>,
    /// Root UAVs (raw buffers) read or written, likewise.
    pub root_uavs: Vec<(u8, V)>,
    /// Root `RaytracingAccelerationStructure` SRVs ([`SLOT_TLAS_BASE`]), likewise.
    pub root_tlas: Vec<(u8, V)>,
    /// Table buffers read by record (`HostShader::record_srvs`), by place.
    pub record_srvs: Vec<u8>,
    pub flags: u64,
    /// Heap handles made with a non-uniform index.
    pub nonuniform_handles: u32,
    /// Heap indices read from the host's slot table (`lower/slot_view.rs`),
    /// for `VICTORY_SLOT_VIEW_NONUNIFORM`.
    pub slot_viewed: std::collections::HashSet<V>,
    /// A compute shader with this thread-group size.
    pub threads: Option<[u32; 3]>,
    /// A compute program that takes derivatives from its thread quads
    /// (`VICTORY_COMPUTE_QUAD_LOD`): the module then names validator 1.8,
    /// whose rules allow them in compute (under 1.6's, the validator calls
    /// them "incompatible with the shader stage (cs)").
    pub quad_derivatives: bool,
    /// The wave size a compute shader requires (`WaveSize`).
    pub wave_size: Option<u32>,
    /// Thread-group shared memory, in dwords.
    pub lds_dwords: u32,
    /// The clean-up drops the group barriers that order no shared-memory access
    /// (`bitcode/barriers.rs`; a console wave64 program run as two host waves, with
    /// `VICTORY_WAVE_EXCHANGE_OPT`).
    pub prune_barriers: bool,
    lds: Option<V>,
    main: V,
    pub entry: usize,
    /// [`Shader::clean_up`] has run.
    cleaned: bool,
    /// Mesh: the entry's `SetMeshOutputCounts` of the declared maxima and
    /// the culls after it, while they may still give way to the program's
    /// own counts (`lower/mesh_counts.rs`).
    pub mesh_prologue: Option<(V, Vec<V>)>,
    /// Mesh: each allocation request lowered (`s_sendmsg` GS_ALLOC_REQ):
    /// m0's value, its block and the place in that block's body.
    pub mesh_allocs: Vec<(V, usize, usize)>,
}

impl Shader {
    pub fn new(pixel: bool) -> Self {
        let mut m = Module::default();
        let void = m.void();
        let i1 = m.int(1);
        let i8 = m.int(8);
        let i32 = m.int(32);
        let f32 = m.float();
        let i8p = m.ptr(i8);
        let handle = m.named_struct("dx.types.Handle", vec![i8p]);
        let props = m.named_struct("dx.types.ResourceProperties", vec![i32, i32]);
        let bind = m.named_struct("dx.types.ResBind", vec![i32, i32, i32, i8]);
        let cbuf_ret = m.named_struct("dx.types.CBufRet.i32", vec![i32, i32, i32, i32]);
        let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32, f32, f32, f32, i32]);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        let main = m.function("main", main_ty, None, true);
        let entry = m.new_block();
        Shader {
            m,
            t: Types {
                void,
                i1,
                i32,
                f32,
                handle,
                props,
                bind,
                cbuf_ret,
                res_ret,
            },
            pixel,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh: None,
            geometry: None,
            user_data: 0,
            samplers: 0,
            cmp_samplers: 0,
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_tlas: Vec::new(),
            record_srvs: Vec::new(),
            flags: 0,
            nonuniform_handles: 0,
            slot_viewed: std::collections::HashSet::new(),
            threads: None,
            quad_derivatives: false,
            wave_size: None,
            lds_dwords: 0,
            prune_barriers: false,
            lds: None,
            cleaned: false,
            mesh_prologue: None,
            mesh_allocs: Vec::new(),
            main,
            entry,
        }
    }

    /// The thread-group shared memory: `[lds_dwords x i32]` in address
    /// space 3.
    pub fn lds(&mut self) -> V {
        if let Some(g) = self.lds {
            return g;
        }
        let arr = self.m.array(self.lds_dwords, self.t.i32);
        let g = self.m.global("lds", arr, 3);
        self.lds = Some(g);
        g
    }

    /// Calls `dx.op.<name>` (class and overload) with `opcode` and `args`.
    pub fn op(
        &mut self,
        block: usize,
        name: &str,
        attr: Attr,
        ret: Ty,
        opcode: u32,
        args: &[V],
    ) -> V {
        let mut params = vec![self.t.i32];
        params.extend(args.iter().map(|&a| self.m.type_of(a)));
        let fty = self.m.func_ty(ret, params);
        self.m.ptr(fty);
        let f = self
            .m
            .function(&format!("dx.op.{name}"), fty, Some(attr), false);
        let mut all = vec![self.m.i32(opcode)];
        all.extend(args);
        self.m.call(block, f, all)
    }

    /// The handle of the user-data constant buffer, made in the entry block.
    pub fn user_data_handle(&mut self) -> V {
        let bind = [
            self.m.i32(0),
            self.m.i32(0),
            self.m.i32(USER_DATA_SPACE),
            self.m.i8(2), // CBV
        ];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let block = self.entry;
        let (i, f) = (self.m.i32(0), self.m.bool(false));
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, i, f],
        );
        // The size is known in `finish`, which fixes this placeholder.
        self.annotate(block, h, 13, u32::MAX)
    }

    /// The handle of the root CBV of root parameter `slot`, made in the
    /// entry block.
    pub fn root_cbv_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, h)) = self.root_cbvs.iter().find(|r| r.0 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(ROOT_CBV_SPACE), self.m.i8(2)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        let h = self.annotate(block, h, 13, 65536);
        self.root_cbvs.push((slot, h));
        h
    }

    /// The handle of the root SRV (a raw buffer) of root parameter `slot`.
    pub fn root_srv_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, h)) = self.root_srvs.iter().find(|r| r.0 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(ROOT_CBV_SPACE), self.m.i8(0)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        let h = self.annotate(block, h, 11, 0);
        self.flags |= flags::RAW_BUFFERS;
        self.root_srvs.push((slot, h));
        h
    }

    /// The handle of a root `RaytracingAccelerationStructure` SRV at `t<slot>`
    /// in [`ROOT_CBV_SPACE`], made in the entry block.
    pub fn root_tlas_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, h)) = self.root_tlas.iter().find(|r| r.0 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(ROOT_CBV_SPACE), self.m.i8(0)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        // DXIL ResourceKind::RTAccelerationStructure = 16, props1 = 0.
        let h = self.annotate(block, h, 16, 0);
        self.root_tlas.push((slot, h));
        h
    }

    /// Allocates a DXR 1.1 `RayQuery` handle (`dx.op.allocateRayQuery`).
    pub fn allocate_ray_query(&mut self, block: usize, const_ray_flags: u32) -> V {
        self.flags |= flags::RAYTRACING_TIER_1_1;
        let f = self.m.i32(const_ray_flags);
        let i32t = self.t.i32;
        self.op(
            block,
            "allocateRayQuery",
            Attr::NoUnwind,
            i32t,
            rq_op::ALLOCATE,
            &[f],
        )
    }

    /// Starts an inline ray traversal (`dx.op.rayQuery_TraceRayInline`).
    #[allow(clippy::too_many_arguments)]
    pub fn ray_query_trace_inline(
        &mut self,
        block: usize,
        rq: V,
        tlas: V,
        ray_flags: V,
        instance_mask: V,
        origin: [V; 3],
        tmin: V,
        dir: [V; 3],
        tmax: V,
    ) {
        self.flags |= flags::RAYTRACING_TIER_1_1;
        let void = self.t.void;
        self.op(
            block,
            "rayQuery_TraceRayInline",
            Attr::NoUnwind,
            void,
            rq_op::TRACE_INLINE,
            &[
                rq,
                tlas,
                ray_flags,
                instance_mask,
                origin[0],
                origin[1],
                origin[2],
                tmin,
                dir[0],
                dir[1],
                dir[2],
                tmax,
            ],
        );
    }

    /// Advances an inline ray query (`dx.op.rayQuery_Proceed.i1`); returns `i1`.
    pub fn ray_query_proceed(&mut self, block: usize, rq: V) -> V {
        self.flags |= flags::RAYTRACING_TIER_1_1;
        let i1t = self.t.i1;
        self.op(
            block,
            "rayQuery_Proceed.i1",
            Attr::NoUnwind,
            i1t,
            rq_op::PROCEED,
            &[rq],
        )
    }

    /// Aborts traversal (`dx.op.rayQuery_Abort`).
    pub fn ray_query_abort(&mut self, block: usize, rq: V) {
        self.flags |= flags::RAYTRACING_TIER_1_1;
        let void = self.t.void;
        self.op(
            block,
            "rayQuery_Abort",
            Attr::NoUnwind,
            void,
            rq_op::ABORT,
            &[rq],
        );
    }

    /// Commits the current non-opaque triangle candidate (`dx.op.rayQuery_CommitNonOpaqueTriangleHit`).
    pub fn ray_query_commit_non_opaque(&mut self, block: usize, rq: V) {
        self.flags |= flags::RAYTRACING_TIER_1_1;
        let void = self.t.void;
        self.op(
            block,
            "rayQuery_CommitNonOpaqueTriangleHit",
            Attr::NoUnwind,
            void,
            rq_op::COMMIT_NON_OPAQUE_TRIANGLE,
            &[rq],
        );
    }

    /// Scalar `i32` state getter (`dx.op.rayQuery_StateScalar.i32`).
    pub fn ray_query_state_i32(&mut self, block: usize, rq: V, opcode: u32) -> V {
        self.flags |= flags::RAYTRACING_TIER_1_1;
        let i32t = self.t.i32;
        self.op(
            block,
            "rayQuery_StateScalar.i32",
            Attr::ReadOnly,
            i32t,
            opcode,
            &[rq],
        )
    }

    /// Scalar `i1` state getter (`dx.op.rayQuery_StateScalar.i1`).
    pub fn ray_query_state_i1(&mut self, block: usize, rq: V, opcode: u32) -> V {
        self.flags |= flags::RAYTRACING_TIER_1_1;
        let i1t = self.t.i1;
        self.op(
            block,
            "rayQuery_StateScalar.i1",
            Attr::ReadOnly,
            i1t,
            opcode,
            &[rq],
        )
    }

    /// Scalar `f32` state getter (`dx.op.rayQuery_StateScalar.f32`).
    pub fn ray_query_state_f32(&mut self, block: usize, rq: V, opcode: u32) -> V {
        self.flags |= flags::RAYTRACING_TIER_1_1;
        let f32t = self.t.f32;
        self.op(
            block,
            "rayQuery_StateScalar.f32",
            Attr::ReadOnly,
            f32t,
            opcode,
            &[rq],
        )
    }

    /// Vector `f32` component state getter (`dx.op.rayQuery_StateVector.f32`).
    pub fn ray_query_state_vec_f32(&mut self, block: usize, rq: V, opcode: u32, comp: u8) -> V {
        self.flags |= flags::RAYTRACING_TIER_1_1;
        let f32t = self.t.f32;
        let c = self.m.i8(comp);
        self.op(
            block,
            "rayQuery_StateVector.f32",
            Attr::ReadOnly,
            f32t,
            opcode,
            &[rq, c],
        )
    }

    /// Matrix `f32` (3x4) element state getter (`dx.op.rayQuery_StateMatrix.f32`).
    pub fn ray_query_state_matrix_f32(
        &mut self,
        block: usize,
        rq: V,
        opcode: u32,
        row: u8,
        col: u8,
    ) -> V {
        self.flags |= flags::RAYTRACING_TIER_1_1;
        let f32t = self.t.f32;
        let r = self.m.i32(u32::from(row));
        let c = self.m.i8(col);
        self.op(
            block,
            "rayQuery_StateMatrix.f32",
            Attr::ReadOnly,
            f32t,
            opcode,
            &[rq, r, c],
        )
    }

    /// The handle of the root UAV (a raw buffer) of root parameter `slot`:
    /// `u<slot>` in [`ROOT_CBV_SPACE`].
    pub fn root_uav_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, h)) = self.root_uavs.iter().find(|r| r.0 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(ROOT_CBV_SPACE), self.m.i8(1)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        let h = self.annotate(block, h, 11 | 0x1000, 0);
        self.flags |= flags::RAW_BUFFERS;
        self.root_uavs.push((slot, h));
        h
    }

    /// The handle of immediate sampler `n` (a comparison sampler when its
    /// bit in `cmp_samplers` is set).
    pub fn sampler_handle(&mut self, block: usize, n: u32) -> V {
        let bind = [
            self.m.i32(n),
            self.m.i32(n),
            self.m.i32(SAMPLER_SPACE),
            self.m.i8(3), // sampler
        ];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let (i, f) = (self.m.i32(n), self.m.bool(false));
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, i, f],
        );
        let cmp = if self.cmp_samplers >> n & 1 != 0 {
            0x8000
        } else {
            0
        };
        self.annotate(block, h, 14 | cmp, 0)
    }

    pub fn annotate(&mut self, block: usize, h: V, props0: u32, props1: u32) -> V {
        let p = [self.m.i32(props0), self.m.i32(props1)];
        let p = self.m.aggregate(self.t.props, &p);
        self.op(
            block,
            "annotateHandle",
            Attr::ReadNone,
            self.t.handle,
            216,
            &[h, p],
        )
    }

    /// A descriptor heap handle, annotated with `props`; `nonuniform` when
    /// the index may differ between lanes (`NonUniformResourceIndex`).
    pub fn heap_handle(
        &mut self,
        block: usize,
        index: V,
        sampler: bool,
        nonuniform: bool,
        props: (u32, u32),
    ) -> V {
        let limit = view_index_clamp(view_heap_limit(), super::lower::bindless::live());
        self.heap_handle_to(block, index, sampler, nonuniform, props, limit)
    }

    /// [`Shader::heap_handle`] with view indices clamped to `limit` (0: not
    /// clamped) instead of the view limit: the memory path's views
    /// ([`MEMORY_VIEW_LIMIT`]).
    pub fn heap_handle_to(
        &mut self,
        block: usize,
        index: V,
        sampler: bool,
        nonuniform: bool,
        props: (u32, u32),
        limit: u32,
    ) -> V {
        // `VICTORY_SLOT_VIEW_NONUNIFORM`: an index read from the host's
        // slot table is the lane's own (`NonUniformResourceIndex`).
        let nonuniform = nonuniform
            || (!sampler
                && super::lower::slot_view_nonuniform()
                && self.slot_viewed.contains(&index));
        // a view index past the host heap (`set_view_heap_limit`) reads its null slot instead
        // (as `dx.op.binary` UMin: a compare and select emitted here made the bitcode invalid)
        let index = if !sampler && limit != 0 {
            let null = self.m.i32(limit);
            let i32t = self.t.i32;
            let v = self.op(
                block,
                "binary.i32",
                Attr::ReadNone,
                i32t,
                40,
                &[index, null],
            );
            self.m.tag(v, super::bitcode::Tag::Clamp);
            v
        } else if sampler {
            // A sampler heap has at most 2,048 samplers on any host: an
            // index past that (a number read from memory the host has not
            // got yet) stays inside the largest heap there is.
            // shortcut: not the bound heap's own count, which a title
            // heap smaller than 2,048 would need.
            let last = self.m.i32(2047);
            let i32t = self.t.i32;
            let v = self.op(
                block,
                "binary.i32",
                Attr::ReadNone,
                i32t,
                40,
                &[index, last],
            );
            self.m.tag(v, super::bitcode::Tag::Clamp);
            v
        } else {
            index
        };
        self.flags |= if sampler {
            flags::SAMPLER_HEAP
        } else {
            flags::RESOURCE_HEAP
        };
        self.nonuniform_handles += u32::from(nonuniform);
        let (s, n) = (self.m.bool(sampler), self.m.bool(nonuniform));
        let h = self.op(
            block,
            "createHandleFromHeap",
            Attr::ReadNone,
            self.t.handle,
            218,
            &[index, s, n],
        );
        self.annotate(block, h, props.0, props.1)
    }

    /// The clean-up, before anything is declared about the code: a
    /// feature whose last use it removed must not be declared (the
    /// validator compares the flags with what the code uses). With
    /// `VICTORY_PRUNE_ROOTS` (`review.rs`) neither is a root view whose
    /// every use it removed (the table of view strides, `t255`, whose
    /// loads fold away in most mesh programs), so the host binds nothing
    /// for it. [`Shader::finish`] runs it if nothing has; run first, the
    /// root view lists are final after it.
    pub fn clean_up(&mut self) {
        if std::mem::replace(&mut self.cleaned, true) {
            return;
        }
        let _span = crate::phase::enter(crate::phase::Phase::CleanUp);
        let passes = super::shader_opt() & super::bitcode::opt::MODULE;
        if passes == 0 {
            return;
        }
        // Before the passes (it reads the lowering's guard tags); the selects
        // it leaves unused go with the dead-code pass.
        if passes & super::bitcode::opt::DEAD != 0 && super::bitcode::guards::on() {
            self.m.trim_guards();
        }
        self.m.optimise(passes);
        if self.prune_barriers {
            self.m.prune_barriers();
        }
        #[cfg(test)]
        {
            super::bitcode::interp::capture(&self.m);
            super::bitcode::wave_interp::capture(&self.m, self.threads);
        }
        let used = self.m.usage();
        for (flag, used) in [
            (flags::WAVE_OPS, used.wave_ops),
            (flags::INT64, used.int64),
            (flags::TYPED_UAV_LOADS, used.typed_uav_loads),
            (flags::RESOURCE_HEAP, used.heap_views),
            (flags::SAMPLER_HEAP, used.heap_samplers),
            (flags::ATOMIC_TYPED64 | flags::ATOMIC_HEAP64, used.atomic64),
            (flags::RAYTRACING_TIER_1_1, used.raytracing_tier_1_1),
        ] {
            if !used {
                self.flags &= !flag;
            }
        }
        // (dropped only with the dead-code pass: a handle left unread is
        // still made from its binding)
        if passes & super::bitcode::opt::DEAD != 0
            && super::review::on(super::review::Item::PruneRoots)
        {
            let m = &self.m;
            self.root_cbvs.retain(|&(_, h)| m.placed(h));
            self.root_srvs.retain(|&(_, h)| m.placed(h));
            self.root_uavs.retain(|&(_, h)| m.placed(h));
            self.root_tlas.retain(|&(_, h)| m.placed(h));
            // (the root views are the only raw buffers declared)
            if self.root_srvs.is_empty() && self.root_uavs.is_empty() {
                self.flags &= !flags::RAW_BUFFERS;
            }
        }
    }

    /// The finished container.
    pub fn finish(mut self) -> Vec<u8> {
        let _span = crate::phase::enter(crate::phase::Phase::Dxil);
        if self.pixel {
            container::settle_row_modes(&mut self.inputs);
        }
        let ud_size = (self.user_data * 4).next_multiple_of(16);
        self.fix_user_data_size(ud_size);
        self.clean_up();
        let mut resources = None;
        let mut bindings = Vec::new();
        let i32c = |s: &mut Self, v: u32| {
            let c = s.m.i32(v);
            s.m.md_value(c)
        };
        if self.user_data > 0
            || self.samplers > 0
            || !self.root_cbvs.is_empty()
            || !self.root_srvs.is_empty()
            || !self.root_tlas.is_empty()
            || !self.root_uavs.is_empty()
        {
            let empty = self.m.md_str("");
            let mut cbvs = None;
            let mut cbv_list = Vec::new();
            if self.user_data > 0 {
                let arr = self.m.array(self.user_data.next_multiple_of(4), self.t.i32);
                let ty = self.m.named_struct("UserData", vec![arr]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let ops = vec![
                    Some(i32c(&mut self, 0)),
                    Some(self.m.md_value(u)),
                    Some(empty),
                    Some(i32c(&mut self, USER_DATA_SPACE)),
                    Some(i32c(&mut self, 0)),
                    Some(i32c(&mut self, 1)),
                    Some(i32c(&mut self, ud_size)),
                    None,
                ];
                cbv_list.push(Some(self.m.md_node(ops)));
                bindings.push(Binding {
                    kind: 2,
                    space: USER_DATA_SPACE,
                    register: 0,
                    dxil_kind: 13,
                });
            }
            let blob = self.m.array(16384, self.t.i32);
            let ty = self.m.named_struct("RootCbv", vec![blob]);
            let p = self.m.ptr(ty);
            let u = self.m.undef(p);
            for (slot, _) in self.root_cbvs.clone() {
                let ops = vec![
                    Some(i32c(&mut self, cbv_list.len() as u32)),
                    Some(self.m.md_value(u)),
                    Some(empty),
                    Some(i32c(&mut self, ROOT_CBV_SPACE)),
                    Some(i32c(&mut self, u32::from(slot))),
                    Some(i32c(&mut self, 1)),
                    Some(i32c(&mut self, 65536)),
                    None,
                ];
                cbv_list.push(Some(self.m.md_node(ops)));
                bindings.push(Binding {
                    kind: 2,
                    space: ROOT_CBV_SPACE,
                    register: u32::from(slot),
                    dxil_kind: 13,
                });
            }
            if !cbv_list.is_empty() {
                cbvs = Some(self.m.md_node(cbv_list));
            }
            let mut srvs = None;
            let mut list = Vec::new();
            if !self.root_srvs.is_empty() {
                let ty = self
                    .m
                    .named_struct("struct.ByteAddressBuffer", vec![self.t.i32]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                for (n, (slot, _)) in self.root_srvs.clone().into_iter().enumerate() {
                    let ops = vec![
                        Some(i32c(&mut self, n as u32)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, ROOT_CBV_SPACE)),
                        Some(i32c(&mut self, u32::from(slot))),
                        Some(i32c(&mut self, 1)),
                        Some(i32c(&mut self, 11)),
                        Some(i32c(&mut self, 0)),
                        None,
                    ];
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 4,
                        space: ROOT_CBV_SPACE,
                        register: u32::from(slot),
                        dxil_kind: 11,
                    });
                }
            }
            if !self.root_tlas.is_empty() {
                let ty = self
                    .m
                    .named_struct("struct.RaytracingAccelerationStructure", vec![self.t.i32]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                // Extra tag 0 (ElementType) = 4 (I32), as DXC writes it.
                let e0 = Some(i32c(&mut self, 0));
                let e4 = Some(i32c(&mut self, 4));
                let elem_ty = self.m.md_node(vec![e0, e4]);
                for (slot, _) in self.root_tlas.clone() {
                    let id = list.len() as u32;
                    let ops = vec![
                        Some(i32c(&mut self, id)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, ROOT_CBV_SPACE)),
                        Some(i32c(&mut self, u32::from(slot))),
                        Some(i32c(&mut self, 1)),
                        Some(i32c(&mut self, 16)),
                        Some(i32c(&mut self, 0)),
                        Some(elem_ty),
                    ];
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 4,
                        space: ROOT_CBV_SPACE,
                        register: u32::from(slot),
                        dxil_kind: 16,
                    });
                }
            }
            if !list.is_empty() {
                srvs = Some(self.m.md_node(list));
            }
            let mut uavs = None;
            if !self.root_uavs.is_empty() {
                let ty = self
                    .m
                    .named_struct("struct.RWByteAddressBuffer", vec![self.t.i32]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let no = self.m.bool(false);
                let no = self.m.md_value(no);
                let mut list = Vec::new();
                for (n, (slot, _)) in self.root_uavs.clone().into_iter().enumerate() {
                    // Id, variable, name, space, lower bound, range size,
                    // shape (11: raw buffer), globally coherent, counter,
                    // rasterizer ordered, no extra properties.
                    let ops = vec![
                        Some(i32c(&mut self, n as u32)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, ROOT_CBV_SPACE)),
                        Some(i32c(&mut self, u32::from(slot))),
                        Some(i32c(&mut self, 1)),
                        Some(i32c(&mut self, 11)),
                        Some(no),
                        Some(no),
                        Some(no),
                        None,
                    ];
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 7,
                        space: ROOT_CBV_SPACE,
                        register: u32::from(slot),
                        dxil_kind: 11,
                    });
                }
                uavs = Some(self.m.md_node(list));
            }
            let mut samplers = None;
            if self.samplers > 0 {
                let ty = self.m.named_struct("struct.SamplerState", vec![self.t.i32]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let mut list = Vec::new();
                for n in 0..self.samplers {
                    let kind = (self.cmp_samplers >> n & 1) as u32;
                    let ops = vec![
                        Some(i32c(&mut self, n)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, SAMPLER_SPACE)),
                        Some(i32c(&mut self, n)),
                        Some(i32c(&mut self, 1)),
                        // Sampler kind: 1 comparison.
                        Some(i32c(&mut self, kind)),
                        None,
                    ];
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 1,
                        space: SAMPLER_SPACE,
                        register: n,
                        dxil_kind: 14,
                    });
                }
                samplers = Some(self.m.md_node(list));
            }
            resources = Some(self.m.md_node(vec![srvs, uavs, cbvs, samplers]));
            // PSV0 lists them as the module does: CBVs, samplers, SRVs, UAVs.
            bindings.sort_by_key(|b| match b.kind {
                2 => 0,
                1 => 1,
                7 => 3,
                _ => 2,
            });
        }
        if let Some(r) = resources {
            self.m.named_md("dx.resources", vec![r]);
        }

        let graphics = self.threads.is_none() || self.mesh.is_some();
        if graphics {
            // shortcut: every output is declared to depend on every input; the
            // exact sets need a dependence pass. Drivers read this state.
            let scalars = |els: &[SigElement]| {
                els.iter()
                    .filter_map(|e| e.row.map(|r| r * 4 + u32::from(e.col + e.cols)))
                    .max()
                    .unwrap_or(0)
            };
            let (ni, no) = (scalars(&self.inputs), scalars(&self.outputs));
            let mut view = vec![ni, no];
            // Mesh shaders have no inputs: then the primitive outputs' count.
            if self.mesh.is_some() {
                view.push(scalars(&self.prims));
            }
            for _ in 0..ni {
                for k in 0..no.div_ceil(32) {
                    let bits = (no - 32 * k).min(32);
                    view.push(if bits == 32 {
                        u32::MAX
                    } else {
                        (1 << bits) - 1
                    });
                }
            }
            // A geometry shader lists four streams: the other three have
            // no outputs.
            if self.geometry.is_some() {
                view.extend([0, 0, 0]);
            }
            let arr = self.m.array(view.len() as u32, self.t.i32);
            let elems: Vec<V> = view.iter().map(|&v| self.m.i32(v)).collect();
            let arr = self.m.aggregate(arr, &elems);
            let arr = self.m.md_value(arr);
            let view_node = self.m.md_node(vec![Some(arr)]);
            self.m.named_md("dx.viewIdState", vec![view_node]);
        }

        let sigs = if graphics {
            let ins = self.signature_md(self.inputs.clone());
            let outs = self.signature_md(self.outputs.clone());
            let prims = self.signature_md(self.prims.clone());
            Some(self.m.md_node(vec![ins, outs, prims]))
        } else {
            None
        };
        // A pixel shader with an SV_StencilRef output (as DXC collects it).
        if self.pixel && self.outputs.iter().any(|o| o.kind == 20) {
            self.flags |= flags::STENCIL_REF;
        }
        // Entry properties: shader flags (tag 0), geometry state (1),
        // thread-group size (4), wave size (11).
        let mut props = Vec::new();
        if self.flags != 0 {
            props.push(i32c(&mut self, 0));
            let i64t = self.m.int(64);
            let f = self.m.int_const(i64t, self.flags as i64);
            props.push(self.m.md_value(f));
        }
        if let Some(g) = self.geometry {
            // Input primitive, maximum vertices, stream mask (stream 0),
            // output topology, instances.
            props.push(i32c(&mut self, 1));
            let state = [g.input, g.max_vertices, 1, g.topology, g.instances]
                .map(|n| Some(i32c(&mut self, n)));
            props.push(self.m.md_node(state.to_vec()));
        }
        if let Some(threads) = self.threads {
            let t = threads.map(|n| Some(i32c(&mut self, n)));
            let t = self.m.md_node(t.to_vec());
            match self.mesh {
                // Mesh state (tag 9): threads, maximum vertices and
                // primitives, topology, payload bytes.
                Some(mesh) => {
                    props.push(i32c(&mut self, 9));
                    let state = [
                        mesh.max_vertices,
                        mesh.max_primitives,
                        mesh.topology.into(),
                        0,
                    ]
                    .map(|n| Some(i32c(&mut self, n)));
                    let mut node = vec![Some(t)];
                    node.extend(state);
                    props.push(self.m.md_node(node));
                }
                None => {
                    props.push(i32c(&mut self, 4));
                    props.push(t);
                }
            }
        }
        if let Some(n) = self.wave_size {
            props.push(i32c(&mut self, 11));
            let n = Some(i32c(&mut self, n));
            props.push(self.m.md_node(vec![n]));
        }
        let props =
            (!props.is_empty()).then(|| self.m.md_node(props.into_iter().map(Some).collect()));
        let main = self.m.md_value(self.main);
        let name = self.m.md_str("main");
        let entry = self
            .m
            .md_node(vec![Some(main), Some(name), sigs, resources, props]);

        let ident = self.m.md_str("victory");
        let ident = self.m.md_node(vec![Some(ident)]);
        self.m.named_md("llvm.ident", vec![ident]);
        let one = i32c(&mut self, 1);
        let six = i32c(&mut self, 6);
        let version = self.m.md_node(vec![Some(one), Some(six)]);
        self.m.named_md("dx.version", vec![version]);
        if self.quad_derivatives {
            let eight = i32c(&mut self, 8);
            let valver = self.m.md_node(vec![Some(one), Some(eight)]);
            self.m.named_md("dx.valver", vec![valver]);
        } else {
            self.m.named_md("dx.valver", vec![version]);
        }
        // A salt for timing driver compiles (`super::set_salt`): the module's bytes differ, so a
        // driver's shader cache cannot answer for them. `llvm.ident` is what DXC itself writes.
        if let Some(salt) = super::salt() {
            let ident = self.m.md_str(&format!("victory salt {salt:08x}"));
            let node = self.m.md_node(vec![Some(ident)]);
            self.m.named_md("llvm.ident", vec![node]);
        }
        // Program kinds: 0 pixel, 1 vertex, 2 geometry, 5 compute, 13 mesh.
        let (name, kind) = match (self.threads, self.pixel) {
            _ if self.mesh.is_some() => ("ms", 13u32),
            _ if self.geometry.is_some() => ("gs", 2),
            (Some(_), _) => ("cs", 5u32),
            (None, true) => ("ps", 0),
            (None, false) => ("vs", 1),
        };
        let name = self.m.md_str(name);
        let sm = self.m.md_node(vec![Some(name), Some(six), Some(six)]);
        self.m.named_md("dx.shaderModel", vec![sm]);
        self.m.named_md("dx.entryPoints", vec![entry]);

        let bitcode = self.m.write();
        super::bitcode::census::note(&self.m, &bitcode);
        let mut dxil = Vec::with_capacity(24 + bitcode.len());
        dxil.extend((kind << 16 | 0x66).to_le_bytes());
        dxil.extend((((24 + bitcode.len()) / 4) as u32).to_le_bytes());
        dxil.extend(b"DXIL");
        dxil.extend(0x106u32.to_le_bytes());
        dxil.extend(16u32.to_le_bytes());
        dxil.extend((bitcode.len() as u32).to_le_bytes());
        dxil.extend(&bitcode);

        let mut features = 0u64;
        if self.flags & flags::DOUBLES != 0 {
            features |= 0x1;
        }
        if self.flags & flags::STENCIL_REF != 0 {
            features |= 0x200;
        }
        if self.flags & flags::TYPED_UAV_LOADS != 0 {
            features |= 0x800;
        }
        if self.flags & flags::WAVE_OPS != 0 {
            features |= 0x4000;
        }
        if self.flags & flags::INT64 != 0 {
            features |= 0x8000;
        }
        if self.flags & flags::BARYCENTRICS != 0 {
            features |= 0x2_0000;
        }
        if self.flags & flags::RAYTRACING_TIER_1_1 != 0 {
            features |= 0x10_0000;
        }
        if self.flags & flags::RESOURCE_HEAP != 0 {
            features |= 0x200_0000;
        }
        if self.flags & flags::SAMPLER_HEAP != 0 {
            features |= 0x400_0000;
        }
        if self.flags & flags::ATOMIC_TYPED64 != 0 {
            features |= 0x40_0000;
        }
        if self.flags & flags::ATOMIC_HEAP64 != 0 {
            features |= 0x1000_0000;
        }
        let sfi0 = features.to_le_bytes();
        let isg1 = container::signature(&self.inputs, true);
        let osg1 = container::signature(&self.outputs, false);
        let flag = if self.pixel {
            self.outputs.iter().any(|o| (17..=19).contains(&o.kind))
        } else {
            self.outputs.iter().any(|o| o.kind == 3)
        };
        let psv0 = container::psv(&Psv {
            stage: kind as u8,
            flag: flag && self.threads.is_none(),
            inputs: &self.inputs,
            outputs: &self.outputs,
            prims: &self.prims,
            mesh: self.mesh.map(|m| (m, self.lds_dwords * 4)),
            geometry: self.geometry,
            bindings: &bindings,
            threads: self.threads.unwrap_or_default(),
            wave_size: self.wave_size,
            entry_name: self.quad_derivatives,
        });
        let hash = [0u8; 20];
        let psg1 = container::signature(&self.prims, false);
        let mut parts: Vec<(&[u8; 4], &[u8])> =
            vec![(b"SFI0", &sfi0), (b"ISG1", &isg1), (b"OSG1", &osg1)];
        if self.mesh.is_some() {
            parts.push((b"PSG1", &psg1));
        }
        parts.extend([(b"PSV0", &psv0[..]), (b"HASH", &hash), (b"DXIL", &dxil)]);
        container::build(&parts)
    }

    /// The user-data buffer's annotation carries its size, known only now.
    fn fix_user_data_size(&mut self, size: u32) {
        let old = [self.m.i32(13), self.m.i32(u32::MAX)];
        let old = self.m.aggregate(self.t.props, &old);
        let new = [self.m.i32(13), self.m.i32(size)];
        let new = self.m.aggregate(self.t.props, &new);
        self.m.replace_const(old, new);
    }

    fn signature_md(&mut self, elements: Vec<SigElement>) -> Option<Md> {
        if elements.is_empty() {
            return None;
        }
        let mut list = Vec::new();
        for (id, e) in elements.iter().enumerate() {
            let c32 = |s: &mut Self, v: u32| {
                let c = s.m.i32(v);
                Some(s.m.md_value(c))
            };
            let c8 = |s: &mut Self, v: u8| {
                let c = s.m.i8(v);
                Some(s.m.md_value(c))
            };
            let idx = c32(self, e.index);
            let indices = Some(self.m.md_node(vec![idx]));
            let usage = if e.usage != 0 {
                let (tag, mask) = (c32(self, 3), c32(self, u32::from(e.usage)));
                Some(self.m.md_node(vec![tag, mask]))
            } else {
                None
            };
            let ops = vec![
                c32(self, id as u32),
                Some(self.m.md_str(&e.name)),
                c8(self, e.comp),
                c8(self, e.kind),
                indices,
                c8(self, e.interp),
                c32(self, 1),
                c8(self, e.cols),
                c32(self, e.row.unwrap_or(u32::MAX)),
                c8(self, if e.row.is_some() { e.col } else { u8::MAX }),
                usage,
            ];
            list.push(Some(self.m.md_node(ops)));
        }
        Some(self.m.md_node(list))
    }
}
