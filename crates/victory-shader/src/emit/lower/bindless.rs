//! `VICTORY_VK_BINDLESS_VIEWS=1` (off by default; part of the shader cache's
//! key): T3.1 of the structural rewrites (vk/STRUCTURAL-REWRITES-PLAN-2026-12-08.md
//! §4), C2 (`record_index.rs`) ported to the vk host's view table. A view the
//! code picks from the view heap or reads through a table (root type
//! `ResourceHeap` or `Table`, fetched per lane or not; samplers as before) is
//! found through the title's 32-byte record at its slot, read from the card
//! copy of the heap's ring (root SRV [`SLOT_RECORDS`]), and, for a record of a
//! table entry, through entry `i` of the view table, which the host writes when
//! a *view* changes (not when a slot does):
//!
//! ```text
//! rec   = SLOT_RECORDS[32 * min(slot, null - 1)][0..3]   // tag, i, gen | kind << 30
//! mine  = slot < null && rec.tag == vVIE && 1 <= rec.gen <= GEN_MASK && rec.i < VT_CAP
//! e     = min(rec.i, VT_CAP - 1)
//! gb    = SLOT_STRIDES[VT_REC_AT + 16 * e]                // genbank
//! live  = mine && gb & GEN_MASK == rec.gen
//! index = live ? VT_DESC_BASE + 2 * e + (gb >> 31)       // the active bank
//!       : mine ? null                                    // a dead entry: null, as the sync
//!       : min(slot, null)                                // constant, placed, not ours: the slot
//! ```
//!
//! (`null` is the host's null slot, [`view_heap_limit`]; the constants and the
//! same rules in Rust are `shader.rs`'s `VT_*` and [`crate::emit::shader::bindless_route`],
//! which the host's sync uses to skip exactly these records.) The index is a
//! real set-0 descriptor index (dxil-spirv could once convert a program the
//! direct SPIR-V emitter refuses; it is gone): with the switch, the view index clamp
//! everywhere is `VT_DESC_END - 1` (`Shader::heap_handle`), and the direct
//! emitter keeps indices below [`VT_DESC_BASE`] at most the null slot
//! (`emit_spirv/resources.rs`). Code that reads a view's stride or title
//! address by its heap index (`slot_stride`, `slot_address`) reads a view table
//! descriptor's from its view table record ([`Lower::bindless_table_byte`]).
//!
//! Computed once per descriptor load and dword, in the block the load's IR
//! block ends in (`Lower::heap_index`, as `VICTORY_RECORD_VIEWS` learned in
//! run 698); per-lane fetched descriptors in the block of their use.
//!
//! `VICTORY_VK_BINDLESS_VERIFY=1` (with the switch above; also a translation
//! switch): the index is the slot's (the picture as without the switch, and
//! no clamp changes), and every read also decodes its record and view table
//! record and adds one to its class ([`BindlessVerify`]) in the root UAV
//! [`SLOT_RECORD_VERIFY`], from dword [`BINDLESS_VERIFY_AT`].
//!
//! The D3D12 host's record switches (`VICTORY_SLOT_VIEW`, `VICTORY_RECORD_INDEX`,
//! `VICTORY_RECORD_VIEWS`) use the same bytes of the strides buffer: with this
//! switch on they are not consulted for views.

use super::{Attr, Bin, Cast, Lower, Tag, V, pred};
use crate::emit::shader::{
    BINDLESS_VERIFY_AT, BINDLESS_VERIFY_COPIES, BindlessVerify, GEN_MASK, SLOT_ADDRESSES_AT,
    SLOT_RECORDS, SLOT_STRIDES, SLOT_STRIDES_COUNT, Shader, VT_BANK_SHIFT, VT_CAP, VT_DESC_BASE,
    VT_REC_AT, VT_REC_BYTES, view_heap_limit,
};
use crate::emit::{RECORD_VIEW_TAG, SLOT_RECORD_VERIFY};

/// Whether views are found through the view table (or, with [`verify`], only
/// checked against it).
pub(crate) fn views() -> bool {
    #[cfg(test)]
    {
        TEST_VIEWS.with(std::cell::Cell::get)
    }
    #[cfg(not(test))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_VK_BINDLESS_VIEWS").is_some_and(|v| v == "1"))
    }
}

/// Whether the view table is only checked (`VICTORY_VK_BINDLESS_VERIFY=1`,
/// with [`views`]): shaders use the slot and count what the table would give.
pub(crate) fn verify() -> bool {
    #[cfg(test)]
    let asked = TEST_VERIFY.with(std::cell::Cell::get);
    #[cfg(not(test))]
    let asked = {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_VK_BINDLESS_VERIFY").is_some_and(|v| v == "1"))
    };
    views() && asked
}

/// Whether shaders read views at view table descriptors ([`views`], not
/// [`verify`]): the view index clamp is then the view table's end.
pub(crate) fn live() -> bool {
    views() && !verify()
}

#[cfg(test)]
thread_local! {
    /// The switches in this test thread (off unless a test sets them).
    pub(crate) static TEST_VIEWS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(crate) static TEST_VERIFY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `dx.op.binary` UMin of `a` and constant `b`, tagged as a clamp.
fn umin(s: &mut Shader, c: usize, a: V, b: u32) -> V {
    let b = s.m.i32(b);
    let i32t = s.t.i32;
    let v = s.op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[a, b]);
    s.m.tag(v, Tag::Clamp);
    v
}

/// The first `n` dwords at byte `byte` of the raw root view `h`, as integers.
fn load(s: &mut Shader, c: usize, h: V, byte: V, n: u32) -> Vec<V> {
    let iu = s.m.undef(s.t.i32);
    let mask = s.m.i8((1u8 << n) - 1);
    let align = s.m.i32(4);
    let res = s.t.res_ret;
    let r = s.op(
        c,
        "rawBufferLoad.f32",
        Attr::ReadOnly,
        res,
        139,
        &[h, byte, iu, mask, align],
    );
    let i32t = s.t.i32;
    (0..n)
        .map(|k| {
            let f = s.m.extract(c, r, k);
            s.m.cast(c, Cast::Bitcast, f, i32t)
        })
        .collect()
}

/// The null slot index decisions use: the host's ([`view_heap_limit`]), or,
/// where none is set (tests, the D3D12 host), the strides tables' last slot.
fn null_slot() -> u32 {
    match view_heap_limit() {
        0 => SLOT_STRIDES_COUNT - 1,
        n => n,
    }
}

/// The heap index of the view at title slot `slot` (module note), made in
/// block `c`, with the host's null slot `null` (the first past the title's
/// slots, non-zero); with `verify`, `slot` itself, the read's class counted.
pub(crate) fn emit_index(s: &mut Shader, c: usize, slot: V, verify: bool, null: u32) -> V {
    let k = |s: &mut Shader, v: u32| s.m.i32(v);
    // The record of a slot inside the title's heap: the copy holds no more
    // (one past it is the next arena's bytes, or past the buffer).
    let null_v = k(s, null);
    let title = s.m.cmp(c, pred::IULT, slot, null_v);
    let rslot = umin(s, c, slot, null - 1);
    let five = k(s, 5);
    let byte = s.m.bin(c, Bin::Shl, rslot, five);
    let records = s.root_srv_handle(SLOT_RECORDS);
    let rec = load(s, c, records, byte, 3);
    let (tag, i, g) = (rec[0], rec[1], rec[2]);
    // Ours, a table entry with a generation (kind 0, 1..=GEN_MASK).
    let ours_tag = k(s, RECORD_VIEW_TAG);
    let ours = s.m.cmp(c, pred::EQ, tag, ours_tag);
    let one = k(s, 1);
    let g1 = s.m.bin(c, Bin::Sub, g, one);
    let mask = k(s, GEN_MASK);
    let entry = s.m.cmp(c, pred::IULT, g1, mask);
    let mine = s.m.bin(c, Bin::And, title, ours);
    let mine = s.m.bin(c, Bin::And, mine, entry);
    let cap = k(s, VT_CAP);
    let small = s.m.cmp(c, pred::IULT, i, cap);
    let listed = s.m.bin(c, Bin::And, mine, small);
    // The view table record of the entry (entry VT_CAP - 1's for a larger i,
    // unused).
    let e = umin(s, c, i, VT_CAP - 1);
    let four = k(s, VT_REC_BYTES.trailing_zeros());
    let at = s.m.bin(c, Bin::Shl, e, four);
    let base = k(s, VT_REC_AT);
    let at = s.m.bin(c, Bin::Add, at, base);
    let strides = s.root_srv_handle(SLOT_STRIDES);
    let vt = load(s, c, strides, at, if verify { 4 } else { 1 });
    let gen_ = s.m.bin(c, Bin::And, vt[0], mask);
    let same = s.m.cmp(c, pred::EQ, gen_, g);
    if verify {
        let classes = Classes {
            title_mine: mine,
            small,
            same,
            gen_,
            vt: [vt[1], vt[2], vt[3]],
        };
        count(s, c, slot, strides, classes);
        return slot;
    }
    let live = s.m.bin(c, Bin::And, listed, same);
    let bank_shift = k(s, VT_BANK_SHIFT);
    let bank = s.m.bin(c, Bin::LShr, vt[0], bank_shift);
    let desc = s.m.bin(c, Bin::Add, e, e);
    let desc = s.m.bin(c, Bin::Add, desc, bank);
    let desc_base = k(s, VT_DESC_BASE);
    let desc = s.m.bin(c, Bin::Add, desc, desc_base);
    let slot_c = umin(s, c, slot, null);
    let dead = s.m.select(c, listed, null_v, slot_c);
    s.m.select(c, live, desc, dead)
}

/// What [`count`] classes a read by.
struct Classes {
    /// A record of ours of a table entry with a generation, at a title slot.
    title_mine: V,
    /// Its entry below `VT_CAP`.
    small: V,
    /// The view table record holds its generation.
    same: V,
    /// The view table record's generation.
    gen_: V,
    /// The view table record's stride and address.
    vt: [V; 3],
}

/// `VICTORY_VK_BINDLESS_VERIFY`: adds one to the read's class
/// ([`BindlessVerify`], `shader.rs`'s `bindless_verify` the same rules) in
/// copy `slot % 32` of the counters.
fn count(s: &mut Shader, c: usize, slot: V, strides: V, x: Classes) {
    let k = |s: &mut Shader, v: u32| s.m.i32(v);
    // The slot's own stride and address (the per-slot tables the sync keeps).
    let sl = umin(s, c, slot, SLOT_STRIDES_COUNT - 1);
    let two = k(s, 2);
    let sbyte = s.m.bin(c, Bin::Shl, sl, two);
    let stride = load(s, c, strides, sbyte, 1)[0];
    let three = k(s, 3);
    let abyte = s.m.bin(c, Bin::Shl, sl, three);
    let addrs = k(s, SLOT_ADDRESSES_AT);
    let abyte = s.m.bin(c, Bin::Add, abyte, addrs);
    let addr = load(s, c, strides, abyte, 2);
    let zero = k(s, 0);
    let any = s.m.bin(c, Bin::Or, addr[0], addr[1]);
    let has = s.m.cmp(c, pred::NE, any, zero);
    let s0 = s.m.cmp(c, pred::EQ, stride, x.vt[0]);
    let s1 = s.m.cmp(c, pred::EQ, addr[0], x.vt[1]);
    let s2 = s.m.cmp(c, pred::EQ, addr[1], x.vt[2]);
    let fields = s.m.bin(c, Bin::And, s0, s1);
    let fields = s.m.bin(c, Bin::And, fields, s2);
    let free = s.m.cmp(c, pred::EQ, x.gen_, zero);
    let class = |s: &mut Shader, v: BindlessVerify| s.m.i32(v as u32);
    // From the last rule to the first.
    let dead = class(s, BindlessVerify::Dead);
    let stale = class(s, BindlessVerify::Stale);
    let mut cl = s.m.select(c, free, dead, stale);
    let missed = class(s, BindlessVerify::Missed);
    cl = s.m.select(c, has, missed, cl);
    let ok = class(s, BindlessVerify::Ok);
    let unchecked = class(s, BindlessVerify::Unchecked);
    let right = s.m.select(c, has, ok, unchecked);
    let wrong = class(s, BindlessVerify::Wrong);
    let listed = s.m.select(c, fields, right, wrong);
    cl = s.m.select(c, x.same, listed, cl);
    let over = class(s, BindlessVerify::Over);
    cl = s.m.select(c, x.small, cl, over);
    let other = class(s, BindlessVerify::Other);
    cl = s.m.select(c, x.title_mine, cl, other);
    // Its dword: copy `slot % 32`, eight dwords a copy.
    let copies = k(s, BINDLESS_VERIFY_COPIES - 1);
    let copy = s.m.bin(c, Bin::And, slot, copies);
    let eight = k(
        s,
        crate::emit::shader::BINDLESS_VERIFY_CLASSES.trailing_zeros(),
    );
    let dword = s.m.bin(c, Bin::Shl, copy, eight);
    let dword = s.m.bin(c, Bin::Add, dword, cl);
    let first = k(s, BINDLESS_VERIFY_AT);
    let dword = s.m.bin(c, Bin::Add, dword, first);
    let byte = s.m.bin(c, Bin::Shl, dword, two);
    let uav = s.root_uav_handle(SLOT_RECORD_VERIFY);
    let iu = s.m.undef(s.t.i32);
    let add = k(s, 0);
    let one = k(s, 1);
    let i32t = s.t.i32;
    s.op(
        c,
        "atomicBinOp.i32",
        Attr::NoUnwind,
        i32t,
        78,
        &[uav, add, byte, iu, iu, one],
    );
}

/// The byte in the strides buffer of field `field` (`VT_REC_STRIDE`,
/// `VT_REC_ADDR`) of the view at heap index `index`: with views read through
/// the view table ([`live`]), its view table record's for a view table
/// descriptor, else `slot_byte` (as `shader.rs`'s `bindless_table_byte`).
/// Without, `slot_byte` itself (nothing emitted).
pub(crate) fn emit_table_byte(s: &mut Shader, c: usize, index: V, slot_byte: V, field: u32) -> V {
    if !live() {
        return slot_byte;
    }
    let base = s.m.i32(VT_DESC_BASE);
    let vt = s.m.cmp(c, pred::IUGE, index, base);
    let off = s.m.bin(c, Bin::Sub, index, base);
    let one = s.m.i32(1);
    let e = s.m.bin(c, Bin::LShr, off, one);
    let e = umin(s, c, e, VT_CAP - 1);
    let four = s.m.i32(VT_REC_BYTES.trailing_zeros());
    let at = s.m.bin(c, Bin::Shl, e, four);
    let first = s.m.i32(VT_REC_AT + field);
    let at = s.m.bin(c, Bin::Add, at, first);
    s.m.select(c, vt, at, slot_byte)
}

impl Lower<'_> {
    /// The heap index of the view at title slot `slot` (a table's or
    /// picked from the heap; not a sampler), in the current block (module
    /// note).
    pub(super) fn bindless_index(&mut self, slot: V) -> V {
        let c = self.cur;
        emit_index(&mut self.s, c, slot, verify(), null_slot())
    }

    /// See [`emit_table_byte`]: in the current block.
    pub(super) fn bindless_table_byte(&mut self, index: V, slot_byte: V, field: u32) -> V {
        let c = self.cur;
        emit_table_byte(&mut self.s, c, index, slot_byte, field)
    }
}

#[cfg(test)]
#[path = "bindless_tests.rs"]
mod tests;
