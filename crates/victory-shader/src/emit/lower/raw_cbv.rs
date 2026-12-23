//! Renderer port 5 (`VICTORY_PORT_CBV`): the constant buffers descriptor tables
//! name, which the host makes afresh for each draw (`victory_gpu::draw`'s
//! tables).
//!
//! - `1` ([`crate::emit::constants_raw`]): read as raw bytes. The host makes
//!   each constant buffer there a raw view, on 16 bytes where the title's
//!   bytes lie in their copy, rather than a constant buffer view on 256 of a
//!   copy filled at submission. Run 339: ~9 ms more of the card a frame (a
//!   raw load misses NVIDIA's constant cache).
//! - `aligned` ([`crate::emit::constants_aligned`]): read as constant buffers
//!   still, the host's view made on 256 bytes below the title's address; the
//!   shader adds the 16-byte rows it starts early by, which the host keeps per
//!   slot in the root SRV `t<SLOT_CBV_ROWS>`.
//!
//! Root constant buffers and those picked from the heap by index are made and
//! read as before.

use super::*;

impl Lower<'_> {
    /// Whether each descriptor `src` can be is loaded from a table.
    fn table_sourced(&self, src: &Source) -> bool {
        let leaves = src.leaves();
        !leaves.is_empty()
            && leaves.iter().all(|leaf| match leaf {
                Source::Loaded { load, .. } | Source::Fetched { load, .. } => self
                    .scalar
                    .get(load)
                    .and_then(|a| self.x.native.layout.get(a.param))
                    .is_some_and(|p| p.root == RootType::Table),
                _ => false,
            })
    }

    /// Whether each descriptor `src` can be has a view-heap index: loaded
    /// from a table, or picked from the heap by index. The rows table holds 0
    /// for every slot the host did not make on 256 bytes below, so adding its
    /// rows is right for both: `VICTORY_PORT_CBV=aligned` reads them for
    /// every such constant buffer, not only those the analysis proves are a
    /// table's (run 350: "some readers skip the row offset").
    fn heap_sourced(&self, src: &Source) -> bool {
        let leaves = src.leaves();
        !leaves.is_empty()
            && leaves.iter().all(|leaf| match leaf {
                Source::Loaded { load, .. } | Source::Fetched { load, .. } => self
                    .scalar
                    .get(load)
                    .and_then(|a| self.x.native.layout.get(a.param))
                    .is_some_and(|p| matches!(p.root, RootType::Table | RootType::ResourceHeap)),
                _ => false,
            })
    }

    /// Whether some descriptor `src` can be is a table's.
    fn any_table_leaf(&self, src: &Source) -> bool {
        src.leaves().iter().any(|leaf| match leaf {
            Source::Loaded { load, .. } | Source::Fetched { load, .. } => self
                .scalar
                .get(load)
                .and_then(|a| self.x.native.layout.get(a.param))
                .is_some_and(|p| p.root == RootType::Table),
            _ => false,
        })
    }

    /// Whether the constant buffer `src` is read as raw bytes
    /// (`VICTORY_PORT_CBV=1`, a table's).
    pub(super) fn table_constants_raw(&self, src: &Source) -> bool {
        crate::emit::constants_raw() && self.table_sourced(src)
    }

    /// `VICTORY_PORT_CBV=aligned`: the 16-byte rows the host's view of the
    /// table constant buffer `src` starts before its bytes (a dword read from
    /// `t<SLOT_CBV_ROWS>` at its heap index), or `None` (not a table's, or
    /// the switch off).
    pub(super) fn constant_rows(&mut self, src: &Source) -> Result<Option<V>, Why> {
        if !crate::emit::constants_aligned() {
            return Ok(None);
        }
        if !self.heap_sourced(src) {
            // A table's constant buffer the rows cannot reach (a leaf with
            // no heap index): the host may have made its view early, and
            // this read would be off by its rows. Counted, to say whether it
            // happens ([`crate::emit::CBV_ROWS_MISSED`]).
            if self.any_table_leaf(src) {
                crate::emit::CBV_ROWS_MISSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            return Ok(None);
        }
        let slot = match src {
            Source::Phi { block, args } => self.descriptor_phi(*block, args, false, 8, None)?,
            _ => self.lane_heap_index(src, false)?,
        };
        let c = self.cur;
        // Inside the table whatever the index: a root view has no bounds.
        let last = self.s.m.i32(crate::emit::SLOT_CBV_ROWS_COUNT - 1);
        let i32t = self.s.t.i32;
        let slot = self
            .s
            .op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[slot, last]);
        self.s.m.tag(slot, Tag::Clamp);
        let two = self.s.m.i32(2);
        let byte = self.s.m.bin(c, Bin::Shl, slot, two);
        let h = self.s.root_srv_handle(crate::emit::SLOT_CBV_ROWS);
        let iu = self.s.m.undef(self.s.t.i32);
        let mask = self.s.m.i8(1);
        let align = self.s.m.i32(4);
        let r = self.s.op(
            c,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            self.s.t.res_ret,
            139,
            &[h, byte, iu, mask, align],
        );
        let f = self.s.m.extract(c, r, 0);
        Ok(Some(self.as_int(f)))
    }

    /// Byte address `a` moved on by `rows` 16-byte rows.
    pub(super) fn row_bytes(&mut self, a: V, rows: V) -> V {
        let c = self.cur;
        let four = self.s.m.i32(4);
        let bytes = self.s.m.bin(c, Bin::Shl, rows, four);
        self.s.m.bin(c, Bin::Add, a, bytes)
    }
}

// Slices K and P of review3 step 4 (`VICTORY_RECORD_ROOTS=1`, or `TEST_K` in
// tests): a table's constant buffers read through root CBVs
// [`crate::emit::shader::ROOT_CBV0`] + k (the host binds each at its bytes'
// place aligned down to 256, and the 16-byte rows it starts early by in
// dword k of the per-draw parameters, `t<SLOT_ROOT_PARAMS>`); its buffers
// read untyped through root SRVs [`crate::emit::shader::ROOT_SRV0`] + j,
// bounded by dword 16 + j.
#[cfg(test)]
thread_local! {
    /// Slice K in this test thread.
    pub(crate) static TEST_K: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

thread_local! {
    /// The places below which a table's constant buffers (K) and buffers (P)
    /// become root views in this thread's translation: 16 each, unless
    /// [`with_view_limits`] holds fewer (the root budget,
    /// `crate::emit::within_root_budget`).
    static VIEW_LIMITS: std::cell::Cell<(u32, u32)> = const { std::cell::Cell::new((16, 16)) };
}

/// Runs `f` (a translation) with root views of tables only below places
/// `limits` (K, P).
pub(crate) fn with_view_limits<R>(limits: (u32, u32), f: impl FnOnce() -> R) -> R {
    struct Restore((u32, u32));
    impl Drop for Restore {
        fn drop(&mut self) {
            VIEW_LIMITS.with(|l| l.set(self.0));
        }
    }
    let _restore = Restore(VIEW_LIMITS.with(|l| l.replace(limits)));
    f()
}

/// `VICTORY_RECORD_ROOTS_ONLY` (part of the cache's key; cpath 11-29): which
/// of slices K (constant buffers) and P (buffers) become root views. Unset or
/// `k`, K alone: slice P's root SRVs over home memory hang mission 1 with
/// `VICTORY_VRAM_HOME` (run 763; K alone ran clean, 761), so they wait for a
/// fix. `kp` both, `p` P alone. Slice A is as without it. Whether (K, P) may
/// be made.
fn slices() -> (bool, bool) {
    #[cfg(test)]
    {
        (true, true)
    }
    #[cfg(not(test))]
    {
        static ON: std::sync::OnceLock<(bool, bool)> = std::sync::OnceLock::new();
        *ON.get_or_init(
            || match std::env::var("VICTORY_RECORD_ROOTS_ONLY").as_deref() {
                Ok("kp") => (true, true),
                Ok("p") => (false, true),
                _ => (true, false),
            },
        )
    }
}

#[cfg(test)]
thread_local! {
    /// `VICTORY_RECORD_BUFFERS` in this test thread.
    pub(crate) static TEST_RECORD_BUFFERS: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// `VICTORY_RECORD_BUFFERS=1` (part of the cache's key; stage 2a,
/// cpath/stage2a-design.md): slice P's buffers are read by their record on
/// the card ([`Lower::record_buffer`]), not through root SRVs.
pub(crate) fn record_buffers() -> bool {
    #[cfg(test)]
    {
        TEST_RECORD_BUFFERS.with(std::cell::Cell::get)
    }
    #[cfg(not(test))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            roots_k() && std::env::var_os("VICTORY_RECORD_BUFFERS").is_some_and(|v| v == "1")
        })
    }
}

thread_local! {
    /// `VICTORY_RECORD_BUFFERS_VERIFY` in this test thread.
    pub(crate) static TEST_VERIFY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

thread_local! {
    /// This thread's translation leaves stage 2a out
    /// (`VICTORY_RECORD_BUFFERS_SKIP`: [`crate::emit::translate_without_record_buffers`]).
    static SKIP_RECORD_BUFFERS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// [`record_buffers`] for the program being translated now: off for one
/// translated with [`crate::emit::translate_without_record_buffers`].
pub(crate) fn record_buffers_here() -> bool {
    record_buffers() && !SKIP_RECORD_BUFFERS.with(std::cell::Cell::get)
}

/// Runs `f` with stage 2a left out of this thread's translations.
pub(crate) fn without_record_buffers<R>(f: impl FnOnce() -> R) -> R {
    let was = SKIP_RECORD_BUFFERS.with(|c| c.replace(true));
    let r = f();
    SKIP_RECORD_BUFFERS.with(|c| c.set(was));
    r
}

/// Where slice P reads a table buffer: the handle, the byte of the view's
/// first byte in it, and the view's bytes (reads at or past them give 0).
#[derive(Clone, Copy)]
pub(crate) struct PView {
    pub(crate) h: V,
    pub(crate) base: V,
    pub(crate) bytes: V,
    /// `VICTORY_RECORD_BUFFERS`: whether the record is read through its
    /// window, the window's slot (else the null slot) and the view's own
    /// slot (else the null slot).
    pub(crate) split: Option<Split>,
}

/// A table buffer read by record ([`PView::split`]).
#[derive(Clone, Copy)]
pub(crate) struct Split {
    /// Read through its window.
    pub(crate) ok: V,
    /// The window's slot where `ok`, else the null slot.
    pub(crate) window_only: V,
    /// The view's own slot where not `ok`, else the null slot.
    pub(crate) slot_only: V,
    /// The record's address, bits 0-31 and 32-39.
    pub(crate) lo: V,
    pub(crate) hi: V,
    /// Its window is the home arena's (else the table's).
    pub(crate) home: V,
    /// Verifying: the host made the view's slot for this record at the
    /// draw (else true).
    pub(crate) made: V,
    /// Verifying: the slot read beside the window's, the view's own where
    /// `made`, else the null slot.
    pub(crate) verify_slot: V,
    /// Verifying: the route's rules (tagged, the check, whole, held, in the
    /// table, placed, not dynamic, ok).
    pub(crate) rules: [V; 8],
    /// Verifying: what the card read and decided, for the dump
    /// (`RECORD_BUFFERS_DUMP_AT`).
    pub(crate) dump: [V; 32],
}

/// `VICTORY_RECORD_BUFFERS_VERIFY=1` (part of the cache's key; main, after
/// run 822): a read through a window also reads the view's own slot (made
/// by the host for every record then) and counts where the two differ, by
/// window, into the root UAV `SLOT_RECORD_VERIFY` from
/// [`crate::emit::RECORD_BUFFERS_VERIFY_AT`], logging the first records'
/// addresses.
pub(crate) fn record_buffers_verify() -> bool {
    #[cfg(test)]
    {
        TEST_VERIFY.with(std::cell::Cell::get) && record_buffers()
    }
    #[cfg(not(test))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            record_buffers()
                && std::env::var_os("VICTORY_RECORD_BUFFERS_VERIFY").is_some_and(|v| v == "1")
        })
    }
}

/// `VICTORY_RECORD_BUFFERS_VERIFY_WRITES=0` (part of the cache's key; main,
/// after run 833): verifying, the slot reads stay but nothing is counted or
/// logged (whether a hang is the writes' or the reads').
pub(crate) fn record_buffers_verify_writes() -> bool {
    #[cfg(test)]
    {
        true
    }
    #[cfg(not(test))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            std::env::var_os("VICTORY_RECORD_BUFFERS_VERIFY_WRITES").is_none_or(|v| v != "0")
        })
    }
}

/// Whether a table's constant buffers and untyped buffers become root views.
pub(crate) fn roots_k() -> bool {
    #[cfg(test)]
    if TEST_K.with(std::cell::Cell::get) {
        return true;
    }
    super::record_views::roots()
}

impl<'a> Lower<'a> {
    /// The place of `u` among the program's table resources of kind `kind`,
    /// if below 16.
    fn table_place(&self, u: &UsedResource, kind: ResourceType) -> Option<u32> {
        if u.root != RootType::Table || u.kind != kind {
            return None;
        }
        let k = self
            .x
            .native
            .used
            .iter()
            .filter(|v| v.root == RootType::Table && v.kind == kind)
            .position(|v| std::ptr::eq(v, u))?;
        (k < 16).then_some(k as u32)
    }

    /// Slice K: the root CBV of table constant buffer `u` (its place among
    /// the program's table constant buffers), or `None`.
    pub(super) fn k_root(&self, u: Option<&UsedResource>) -> Option<u32> {
        if !roots_k() {
            return None;
        }
        if !slices().0 {
            return None;
        }
        let limit = VIEW_LIMITS.with(|l| l.get().0);
        self.table_place(u?, ResourceType::Cbv)
            .filter(|&k| k < limit)
    }

    /// Slice P: the root SRV of table buffer `u` read untyped, or `None`.
    /// All or nothing per buffer: only one every access of which (in the
    /// program) is a plain untyped load at a byte offset, so the host may
    /// leave the table's slot unmade exactly when the shader declares the
    /// root SRV.
    pub(super) fn p_root(&self, u: Option<&UsedResource>) -> Option<u32> {
        if !roots_k() || !(slices().1 || record_buffers_here()) {
            return None;
        }
        let u = u?;
        let j = self
            .table_place(u, ResourceType::Srv)
            .filter(|&j| j < VIEW_LIMITS.with(|l| l.get().1))?;
        let p = self.x.p;
        let all = self.descriptors.iter().all(|(&((b, i), sampler), &src)| {
            if sampler || !self.used_kind(src).is_some_and(|v| std::ptr::eq(v, u)) {
                return true;
            }
            let Some(inst) = p.blocks.get(b).and_then(|blk| blk.insts.get(i)) else {
                return false;
            };
            let name = inst.name();
            let plain = matches!(
                name,
                "buffer_load_dword"
                    | "buffer_load_dwordx2"
                    | "buffer_load_dwordx3"
                    | "buffer_load_dwordx4"
            );
            let crate::gfx10::Fields::Buffer {
                idxen,
                lds,
                tfe,
                format,
                ..
            } = &inst.fields
            else {
                return false;
            };
            plain
                && !*lds
                && !*tfe
                && format.is_none()
                && (!*idxen || (u.stride >= 4 && u.stride.is_multiple_of(4)))
        });
        all.then_some(j)
    }

    /// Slice K: the rows table constant buffer `k`'s root CBV starts early by.
    pub(super) fn k_rows(&mut self, k: u32) -> V {
        self.root_param(k)
    }

    /// Slice K: dword `x` read from root CBV `k` at byte `byte` of its view
    /// (before the rows it starts early by), or 0 at or past the view's
    /// bytes (dword 32 + k of the parameters). A root CBV has no size of its
    /// own: unbounded, a read past the view gave the memory after it (with
    /// `VICTORY_VRAM_HOME`, live title memory; cpath 11-29, mission 1's
    /// tiled-shadow hang), where the console's descriptor and a sized host
    /// view give 0.
    pub(super) fn k_bounded(&mut self, k: u32, byte: V, x: V) -> V {
        let inside = self.k_inside(k, byte);
        let zero = self.s.m.i32(0);
        self.s.m.select(self.cur, inside, x, zero)
    }

    /// Slice K: whether the dword at `byte` of root CBV `k`'s view lies in
    /// its bytes ([`Lower::k_bounded`]).
    pub(super) fn k_inside(&mut self, k: u32, byte: V) -> V {
        let c = self.cur;
        let bytes = self.root_param(32 + k);
        let four = self.s.m.i32(4);
        let end = self.s.m.bin(c, Bin::Add, byte, four);
        // `end` wraps below `byte` for a byte within 4 of 2^32: outside too.
        let inside = self.s.m.cmp(c, pred::IULE, end, bytes);
        let after = self.s.m.cmp(c, pred::IUGT, end, byte);
        self.s.m.bin(c, Bin::And, inside, after)
    }

    /// Slice P, a read by index: every site of a buffer `p_root` roots reads
    /// its root SRV, by index too, or the title slot the host leaves unmade
    /// would be read (11-29: 2,129 programs, 13,858 sites; run 717 drew a
    /// hi-vis vest black). The element's byte is index * stride + `off`.
    /// The load (of the dwords in `mask`) and that byte.
    pub(super) fn p_indexed(
        &mut self,
        v: PView,
        index: V,
        stride: u32,
        off: V,
        mask: V,
        count: u32,
    ) -> (V, V, Option<(V, V)>) {
        let c = self.cur;
        let size = self.s.m.i32(stride);
        let at = self.s.m.bin(c, Bin::Mul, index, size);
        let byte = self.s.m.bin(c, Bin::Add, at, off);
        let valid = self.p_bound(v.bytes, byte, Some((index, stride)), count);
        let byte = self.s.m.bin(c, Bin::Add, v.base, byte);
        let byte = self.inside_or_zero(valid, byte);
        let iu = self.s.m.undef(self.s.t.i32);
        let align = self.s.m.i32(4);
        // By record: the window read raw, and the view's slot read as the
        // structured view the host made there (as the program's own
        // lowering reads it); each the null slot where the other is read.
        // Verifying, the view's slot is read always (the host made it).
        let verify = record_buffers_verify();
        let (h, alt) = match v.split {
            Some(Split {
                ok,
                window_only,
                slot_only,
                verify_slot,
                ..
            }) => {
                let w = self.s.heap_handle(c, window_only, false, false, (11, 0));
                let slot = if verify { verify_slot } else { slot_only };
                let s = self.s.heap_handle(c, slot, false, false, (12, stride));
                let r2 = self.s.op(
                    c,
                    "rawBufferLoad.f32",
                    Attr::ReadOnly,
                    self.s.t.res_ret,
                    139,
                    &[s, index, off, mask, align],
                );
                (w, Some((ok, r2)))
            }
            None => (v.h, None),
        };
        let r = self.s.op(
            c,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            self.s.t.res_ret,
            139,
            &[h, byte, iu, mask, align],
        );
        if let (true, Some(s), Some((_, r2))) = (verify, v.split, alt) {
            self.p_verify(s, r, r2, valid);
        }
        (r, valid, alt)
    }

    /// `VICTORY_RECORD_BUFFERS_VERIFY`: the first dword of the window's
    /// read `a` against the view's own slot's `b` (both `ResRet`s), where
    /// read through the window and inside the record's bytes: counted, and
    /// where they differ counted by window and a record's address logged.
    /// Summed over the wave and written by its first lane alone, into the
    /// card's counters (`SLOT_RECORD_VERIFY`, device memory; main, after run
    /// 833: every lane's atomics on a buffer in system memory are the
    /// suspect of the hangs). With `VICTORY_RECORD_BUFFERS_VERIFY_WRITES=0`
    /// nothing is written (the slot reads stay). Leaves `self.cur` at the
    /// block after the writes.
    pub(super) fn p_verify(&mut self, s: Split, a: V, b: V, valid: V) {
        use crate::emit::{RECORD_BUFFERS_LOG, RECORD_BUFFERS_LOG_AT, RECORD_BUFFERS_VERIFY_AT};
        if !record_buffers_verify_writes() {
            return;
        }
        let c = self.cur;
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let i32t = self.s.t.i32;
        let x = self.s.m.extract(c, a, 0);
        let x = self.as_int(x);
        let y = self.s.m.extract(c, b, 0);
        let y = self.as_int(y);
        let windowed = self.s.m.bin(c, Bin::And, s.ok, valid);
        let compared = self.s.m.bin(c, Bin::And, windowed, s.made);
        let t = self.s.m.bool(true);
        let unmade = self.s.m.bin(c, Bin::Xor, s.made, t);
        let unmade = self.s.m.bin(c, Bin::And, windowed, unmade);
        let differ = self.s.m.cmp(c, pred::NE, x, y);
        let differ = self.s.m.bin(c, Bin::And, differ, compared);
        let not_home = self.s.m.bin(c, Bin::Xor, s.home, t);
        let differ_table = self.s.m.bin(c, Bin::And, differ, not_home);
        let differ_arena = self.s.m.bin(c, Bin::And, differ, s.home);
        // The wave's counts (lanes true), and its first lane.
        self.s.flags |= flags::WAVE_OPS;
        let count = |l: &mut Self, b: V| l.s.op(c, "waveAllOp", Attr::NoUnwind, i32t, 135, &[b]);
        let n = count(self, compared);
        // The discriminator (main, after run 835: no counts at all): every
        // read by record; those the card reads through a window, before the
        // bounds and the mark; and those it reads at the slot whose mark is
        // the record's (the host routed them through a window).
        let all = count(self, t);
        let card_ok = count(self, s.ok);
        let card_not_ok = self.s.m.bin(c, Bin::Xor, s.ok, t);
        let host_window = self.s.m.bin(c, Bin::And, card_not_ok, s.made);
        let disagree = host_window;
        let host_window = count(self, host_window);
        // Of the reads the host routed through a window (the mark is the
        // record's): each rule as the card decided it, and their number.
        let rule_counts: Vec<V> = s
            .rules
            .iter()
            .map(|&r| {
                let x = self.s.m.bin(c, Bin::And, s.made, r);
                count(self, x)
            })
            .collect();
        let routed = count(self, s.made);
        // One read where the routes disagree (the wave's first such lane),
        // all of what the card read for it, for the dump.
        let none_lane = k(self, u32::MAX);
        let lane0 = self
            .s
            .op(c, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
        let mine = self.s.m.select(c, disagree, lane0, none_lane);
        let (minu, unsigned) = (self.s.m.i8(2), self.s.m.i8(1));
        let dpick = self.s.op(
            c,
            "waveActiveOp.i32",
            Attr::NoUnwind,
            i32t,
            119,
            &[mine, minu, unsigned],
        );
        let dany = self.s.m.cmp(c, pred::NE, dpick, none_lane);
        let lane_first = self.s.op(
            c,
            "waveReadLaneFirst.i32",
            Attr::NoUnwind,
            i32t,
            118,
            &[lane0],
        );
        let dpick = self.s.m.select(c, dany, dpick, lane_first);
        let dumped: Vec<V> = s
            .dump
            .iter()
            .map(|&v| {
                self.s.op(
                    c,
                    "waveReadLaneAt.i32",
                    Attr::NoUnwind,
                    i32t,
                    117,
                    &[v, dpick],
                )
            })
            .collect();
        let u = count(self, unmade);
        let dt = count(self, differ_table);
        let da = count(self, differ_arena);
        let lane = self
            .s
            .op(c, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
        let first = self.s.op(
            c,
            "waveReadLaneFirst.i32",
            Attr::NoUnwind,
            i32t,
            118,
            &[lane],
        );
        let is_first = self.s.m.cmp(c, pred::EQ, lane, first);
        // The first differing lane's record (else the first lane's).
        let none = k(self, u32::MAX);
        let mine = self.s.m.select(c, differ, lane, none);
        let (minu, unsigned) = (self.s.m.i8(2), self.s.m.i8(1));
        let pick = self.s.op(
            c,
            "waveActiveOp.i32",
            Attr::NoUnwind,
            i32t,
            119,
            &[mine, minu, unsigned],
        );
        let any = self.s.m.cmp(c, pred::NE, pick, none);
        let pick = self.s.m.select(c, any, pick, first);
        let arena_bit = k(self, 1 << 8);
        let tagged = self.s.m.bin(c, Bin::Or, s.hi, arena_bit);
        let hi = self.s.m.select(c, s.home, tagged, s.hi);
        let at_lane = |l: &mut Self, v: V| {
            l.s.op(
                c,
                "waveReadLaneAt.i32",
                Attr::NoUnwind,
                i32t,
                117,
                &[v, pick],
            )
        };
        let lo = at_lane(self, s.lo);
        let hi = at_lane(self, hi);
        // The first lane writes.
        let (write, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(is_first, write, join));
        let w = write;
        let uav = self.s.root_uav_handle(crate::emit::SLOT_RECORD_VERIFY);
        let iu = self.s.m.undef(i32t);
        let add = |l: &mut Self, dword: u32, value: V| -> V {
            let byte = k(l, 4 * dword);
            let op = k(l, 0);
            l.s.op(
                w,
                "atomicBinOp.i32",
                Attr::NoUnwind,
                i32t,
                78,
                &[uav, op, byte, iu, iu, value],
            )
        };
        add(self, RECORD_BUFFERS_VERIFY_AT, n);
        add(self, RECORD_BUFFERS_VERIFY_AT + 1, dt);
        add(self, RECORD_BUFFERS_VERIFY_AT + 2, da);
        // Read through a window, the slot not made for it (not compared).
        add(self, RECORD_BUFFERS_VERIFY_AT + 6, u);
        add(self, RECORD_BUFFERS_VERIFY_AT + 7, card_ok);
        add(self, RECORD_BUFFERS_VERIFY_AT + 8, host_window);
        add(self, RECORD_BUFFERS_VERIFY_AT + 9, all);
        for (n, &x) in rule_counts.iter().enumerate() {
            add(self, RECORD_BUFFERS_VERIFY_AT + 10 + n as u32, x);
        }
        add(self, RECORD_BUFFERS_VERIFY_AT + 18, routed);
        // The dump: entry `j` (the count's old value) while below the
        // dumps' room, else a scratch entry.
        {
            use crate::emit::{RECORD_BUFFERS_DUMP_AT, RECORD_BUFFERS_DUMPS};
            let (one, zero) = (k(self, 1), k(self, 0));
            let wants = self.s.m.select(w, dany, one, zero);
            let j = add(self, RECORD_BUFFERS_VERIFY_AT + 19, wants);
            let room = k(self, RECORD_BUFFERS_DUMPS);
            let fits = self.s.m.cmp(w, pred::IULT, j, room);
            let fits = self.s.m.bin(w, Bin::And, fits, dany);
            let k32 = k(self, 32);
            let at = self.s.m.bin(w, Bin::Mul, j, k32);
            let first = k(self, RECORD_BUFFERS_DUMP_AT);
            let at = self.s.m.bin(w, Bin::Add, first, at);
            let scratch = k(self, RECORD_BUFFERS_DUMP_AT + RECORD_BUFFERS_DUMPS * 32);
            let at = self.s.m.select(w, fits, at, scratch);
            let four = k(self, 4);
            let byte0 = self.s.m.bin(w, Bin::Mul, at, four);
            let void = self.s.t.void;
            let mask = self.s.m.i8(0xF);
            let align = k(self, 4);
            for q in 0..8u32 {
                let off = k(self, 16 * q);
                let byte = self.s.m.bin(w, Bin::Add, byte0, off);
                let v = &dumped[(4 * q) as usize..(4 * q + 4) as usize];
                self.s.op(
                    w,
                    "rawBufferStore.i32",
                    Attr::NoUnwind,
                    void,
                    140,
                    &[uav, byte, iu, v[0], v[1], v[2], v[3], mask, align],
                );
            }
        }
        // One record a wave into the log (a ring the host reads behind),
        // where any lane differs, else into a scratch pair (dwords 4-5).
        let (one, zero) = (k(self, 1), k(self, 0));
        let logs = self.s.m.select(w, any, one, zero);
        let i = add(self, RECORD_BUFFERS_VERIFY_AT + 3, logs);
        let ring = k(self, RECORD_BUFFERS_LOG - 1);
        let i = self.s.m.bin(w, Bin::And, i, ring);
        let i2 = self.s.m.bin(w, Bin::Shl, i, one);
        let log0 = k(self, RECORD_BUFFERS_LOG_AT);
        let entry = self.s.m.bin(w, Bin::Add, log0, i2);
        let scratch = k(self, RECORD_BUFFERS_VERIFY_AT + 4);
        let dword = self.s.m.select(w, any, entry, scratch);
        let two = k(self, 2);
        let byte = self.s.m.bin(w, Bin::Shl, dword, two);
        let void = self.s.t.void;
        let mask = self.s.m.i8(3);
        let align = k(self, 4);
        self.s.op(
            w,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            void,
            140,
            &[uav, byte, iu, lo, hi, iu, iu, mask, align],
        );
        self.s.m.terminate(w, Term::Br(join));
        self.cur = join;
    }

    /// `byte` where `valid`, else 0: the address a root view is read at.
    /// A root view has no bounds of its own, so a read past its bytes is
    /// not given 0 by the card as a sized view's is: it reads the memory
    /// after them, and past the resource it faults the device (cpath 11-29,
    /// U1: mission 1's tiled-shadow hang, slice P over home memory and card
    /// copies). The result is still made 0 where not `valid`.
    pub(super) fn inside_or_zero(&mut self, valid: V, byte: V) -> V {
        let zero = self.s.m.i32(0);
        self.s.m.select(self.cur, valid, byte, zero)
    }

    /// Slice P: whether a read of `count` dwords at `byte` of root SRV `j` is
    /// inside its bytes (dword 16 + j of the parameters), and for a read by
    /// (index, stride) the index below its elements, as the console bounds
    /// it: past them it reads 0, whatever the byte wraps to.
    pub(super) fn p_bound(
        &mut self,
        bytes: V,
        byte: V,
        by_index: Option<(V, u32)>,
        count: u32,
    ) -> V {
        let c = self.cur;
        let n = self.s.m.i32(4 * count);
        let end = self.s.m.bin(c, Bin::Add, byte, n);
        let inside = self.s.m.cmp(c, pred::IULE, end, bytes);
        match by_index {
            Some((index, stride)) => {
                let size = self.s.m.i32(stride);
                let elements = self.s.m.bin(c, Bin::UDiv, bytes, size);
                let below = self.s.m.cmp(c, pred::IULT, index, elements);
                self.s.m.bin(c, Bin::And, inside, below)
            }
            None => inside,
        }
    }

    /// Slice P: the record count a rooted buffer's descriptor holds, read as
    /// data (elements of `stride` bytes, or bytes), from its root SRV's
    /// bytes (dword 16 + j of the parameters): its title slot, which a
    /// `getDimensions` would read, the host leaves unmade (11-29: every
    /// program with P views read one so, 13,858 sites).
    pub(super) fn p_records(&mut self, bytes: V, stride: u32) -> V {
        if stride > 1 {
            let size = self.s.m.i32(stride);
            self.s.m.bin(self.cur, Bin::UDiv, bytes, size)
        } else {
            bytes
        }
    }

    /// Slice P: where table buffer `j` (its place), read through the
    /// descriptor `src`, is read: its root SRV and the bytes the host gives
    /// in dword 16 + j of the parameters, or with [`record_buffers`] the
    /// window its record names ([`Lower::record_buffer`]).
    pub(super) fn p_view(&mut self, j: u32, src: &Source) -> Result<PView, Why> {
        if record_buffers_here() {
            let Source::Loaded { load, first } = *src else {
                return Err("a table buffer read by record not loaded from its table");
            };
            let v = self.record_buffer(load, first)?;
            // The host leaves its title slot unmade (all or nothing per
            // buffer: `p_root`).
            self.s.record_srvs.push(j as u8);
            return Ok(v);
        }
        let h = self
            .s
            .root_srv_handle(crate::emit::shader::ROOT_SRV0 + j as u8);
        let base = self.s.m.i32(0);
        let bytes = self.root_param(16 + j);
        Ok(PView {
            h,
            base,
            bytes,
            split: None,
        })
    }

    /// `VICTORY_RECORD_BUFFERS`: the window, first byte and bytes of the
    /// buffer view whose record is at dword `first` of what the scalar load
    /// at `load` reads, from the record itself on the card: its upper half
    /// as `crate::emit::shader::record_buffer_check` says, checked against
    /// its lower half (the bound view heap's
    /// title memory, root SRV `SLOT_RECORDS`; the table is given at its
    /// title slots). The address picks a window: one of VICTORY_VRAM_HOME's
    /// arena if it lies in its pages, else one of the C4 table's, title
    /// address = table byte (the four dwords at `RECORD_WINDOWS_AT` of the
    /// strides SRV give both runs' first view heap slots and the arena's
    /// pages). A record not of this form, or a view not whole in its window,
    /// reads as no bytes: 0 everywhere, as a null view does. Made once per
    /// load and dword, in the entry block when the table is at a user-data
    /// address and a constant offset, else in the load's block.
    pub(super) fn record_buffer(&mut self, load: Site, first: u8) -> Result<PView, Why> {
        if !self.x.st.turns.is_empty() {
            return Err("a buffer read by its record beside turns of one console lane");
        }
        let li: &Inst = &self.x.p.blocks[load.0].insts[load.1];
        let entry_key = match &li.fields {
            Fields::Smem {
                base: Operand::Scalar { code, .. },
                offset,
                soffset: Operand::Scalar { code: NULL, .. },
                ..
            } => li
                .read(Reg::S(*code))
                .and_then(|b| self.params.get(&b).copied())
                .map(|(param, dword)| {
                    (
                        param,
                        dword,
                        (*offset as u32).wrapping_add(4 * u32::from(first)),
                    )
                }),
            _ => None,
        };
        if let Some(key) = entry_key
            && let Some(&v) = self.record_buffer_entry.get(&key)
        {
            return Ok(v);
        }
        if let Some(&v) = self.record_buffer_at.get(&(load, first)) {
            return Ok(v);
        }
        let at = if entry_key.is_some() {
            self.s.entry
        } else {
            self.tail.get(load.0).copied().flatten().unwrap_or(self.cur)
        };
        let here = std::mem::replace(&mut self.cur, at);
        let v = self.record_buffer_here(load, first);
        self.cur = if at == here { self.cur } else { here };
        let v = v?;
        self.record_buffer_at.insert((load, first), v);
        if let Some(key) = entry_key {
            self.record_buffer_entry.insert(key, v);
        }
        Ok(v)
    }

    fn record_buffer_here(&mut self, load: Site, first: u8) -> Result<PView, Why> {
        use crate::emit::shader::{
            RECORD_WINDOW_BYTES, RECORD_WINDOW_STEP_LOG2, RECORD_WINDOWS_AT,
            RECORD_WINDOWS_PER_PART, RECORD_WINDOWS_TABLE, SLOT_RECORDS, SLOT_STRIDES,
            SLOT_STRIDES_COUNT, record_window_bytes,
        };
        let (addr, root) = self.descriptor_byte(load, first)?;
        if root != Some(RootType::Table) {
            return Err("a buffer read by record outside a table");
        }
        let c = self.cur;
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let records = self.s.root_srv_handle(SLOT_RECORDS);
        // A root SRV has no bounds: the record's byte stays below 2^21
        // records (the title's heap and the slot table's dynamic run; the
        // host's stand-in of zeros is that long), whatever the table's
        // value is (a table the host made in dynamic slots).
        let i32t = self.s.t.i32;
        let last = k(self, (SLOT_STRIDES_COUNT - 1) * 32);
        let addr = self
            .s
            .op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[addr, last]);
        self.s.m.tag(addr, Tag::Clamp);
        let strides = self.s.root_srv_handle(SLOT_STRIDES);
        let windows = k(self, RECORD_WINDOWS_AT);
        let [table0, home0, home_lo, home_end] = self.load_dwords(strides, windows);
        let more = k(self, RECORD_WINDOWS_AT - 16 * 2);
        let [ring0, ring_lo, ring_end, dynamic_from] = self.load_dwords(strides, more);
        // A table the host made in dynamic slots (its slot at or past the
        // first of them) holds no title records: SLOT_VIEW's slots, and the
        // record read is record 0's (a root SRV has no bounds: the records'
        // buffer need not reach the dynamic run).
        let five = k(self, 5);
        let title_slot = self.s.m.bin(c, Bin::LShr, addr, five);
        let dynamic = self.s.m.cmp(c, pred::IUGE, title_slot, dynamic_from);
        let zero = k(self, 0);
        let any_dynamic = self.s.m.cmp(c, pred::NE, dynamic_from, zero);
        let dynamic = self.s.m.bin(c, Bin::And, dynamic, any_dynamic);
        let addr = self.s.m.select(c, dynamic, zero, addr);
        // The record's two halves (each read inside it): dwords 0-2, and
        // 4-7, the first byte's address bits 0-31, bits 32-39 (with the
        // stride above them), the bytes, the check (dword 3 is the view's
        // host index, stage 2b's).
        let [d0, d1, d2, d3] = self.load_dwords(records, addr);
        let k16 = k(self, 16);
        let at = self.s.m.bin(c, Bin::Add, addr, k16);
        let [lo, hi_stride, size, tag] = self.load_dwords(records, at);
        let mask = k(self, 0xFF);
        let hi = self.s.m.bin(c, Bin::And, hi_stride, mask);
        // `record_buffer_check` of dwords 0-2, as the host wrote it.
        let m1 = k(self, 0x9E37_79B1);
        let m2 = k(self, 0x85EB_CA77);
        let x1 = self.s.m.bin(c, Bin::Mul, d1, m1);
        let x2 = self.s.m.bin(c, Bin::Mul, d2, m2);
        let h = self.s.m.bin(c, Bin::Add, d0, x1);
        let h = self.s.m.bin(c, Bin::Add, h, x2);
        let mix = |l: &mut Self, h: V, shift: u32, by: Option<u32>| {
            let s = k(l, shift);
            let hs = l.s.m.bin(c, Bin::LShr, h, s);
            let h = l.s.m.bin(c, Bin::Xor, h, hs);
            match by {
                Some(m) => {
                    let m = k(l, m);
                    l.s.m.bin(c, Bin::Mul, h, m)
                }
                None => h,
            }
        };
        let h = mix(self, h, 16, Some(0x85EB_CA6B));
        let h = mix(self, h, 13, Some(0xC2B2_AE35));
        let check = mix(self, h, 16, None);
        // Dword 0 ours too (a console descriptor the title placed has no tag).
        let view_tag = k(self, crate::emit::RECORD_VIEW_TAG);
        let tagged = self.s.m.cmp(c, pred::EQ, d0, view_tag);
        // The 64 KiB title page of the first byte (title memory is below
        // 2^40), whether it is VRAM home's class C arena's or the ring's
        // (`VICTORY_RING_HOME`), and the page in its run.
        let page_hi = self.s.m.bin(c, Bin::Shl, hi, k16);
        let page_lo = self.s.m.bin(c, Bin::LShr, lo, k16);
        let page = self.s.m.bin(c, Bin::Or, page_hi, page_lo);
        // Held in the C4 table: the view's first and last pages' bits in the
        // host's bitmap, the raw view at the slot before the table's run
        // (`record_buffer_pages`; a page past the bitmap reads 0: not held).
        let low = k(self, 0xFFFF);
        let in_page = self.s.m.bin(c, Bin::And, lo, low);
        let span = self.s.m.bin(c, Bin::Add, in_page, size);
        let one = k(self, 1);
        let span = self
            .s
            .op(c, "binary.i32", Attr::ReadNone, i32t, 39, &[span, one]);
        let span = self.s.m.bin(c, Bin::Sub, span, one);
        let span = self.s.m.bin(c, Bin::LShr, span, k16);
        let last_page = self.s.m.bin(c, Bin::Add, page, span);
        let bitmap_slot = self.s.m.bin(c, Bin::Sub, table0, one);
        let bitmap = self.s.heap_handle(c, bitmap_slot, false, false, (11, 0));
        let bit = |l: &mut Self, p: V| {
            let three = k(l, 3);
            let at = l.s.m.bin(c, Bin::LShr, p, three);
            let dword = k(l, !3);
            let at = l.s.m.bin(c, Bin::And, at, dword);
            let word = l.load_dword(bitmap, at);
            let thirty_one = k(l, 31);
            let shift = l.s.m.bin(c, Bin::And, p, thirty_one);
            (l.s.m.bin(c, Bin::LShr, word, shift), word)
        };
        let (first_bit, first_word) = bit(self, page);
        let (last_bit, last_word) = bit(self, last_page);
        let first_page = page;
        let both = self.s.m.bin(c, Bin::And, first_bit, last_bit);
        let both = self.s.m.bin(c, Bin::And, both, one);
        let held = self.s.m.cmp(c, pred::NE, both, zero);
        let inside = |l: &mut Self, from: V, end: V| {
            let a = l.s.m.cmp(c, pred::IUGE, page, from);
            let b = l.s.m.cmp(c, pred::IULT, page, end);
            l.s.m.bin(c, Bin::And, a, b)
        };
        let home = inside(self, home_lo, home_end);
        let ring = inside(self, ring_lo, ring_end);
        let t = self.s.m.bool(true);
        let not_home = self.s.m.bin(c, Bin::Xor, home, t);
        let ring = self.s.m.bin(c, Bin::And, ring, not_home);
        let from = self.s.m.select(c, ring, ring_lo, zero);
        let from = self.s.m.select(c, home, home_lo, from);
        let page = self.s.m.bin(c, Bin::Sub, page, from);
        // Window w of the run (one every 2^28 bytes: 2^12 pages), and the
        // first byte's place in it.
        let page_bits = k(self, RECORD_WINDOW_STEP_LOG2 - 16);
        let w = self.s.m.bin(c, Bin::LShr, page, page_bits);
        let in_pages = k(self, (1 << (RECORD_WINDOW_STEP_LOG2 - 16)) - 1);
        let p = self.s.m.bin(c, Bin::And, page, in_pages);
        let p = self.s.m.bin(c, Bin::Shl, p, k16);
        let low = k(self, 0xFFFF);
        let b = self.s.m.bin(c, Bin::And, lo, low);
        let base = self.s.m.bin(c, Bin::Or, p, b);
        let window_base = base;
        // Whole in the window: base + size <= the window's bytes
        // (`record_window_bytes`: 2^29, but a C4 part's last two end 64
        // bytes short of its 4 GiB; base is below 2^28).
        let per_part = k(self, RECORD_WINDOWS_PER_PART - 1);
        let i = self.s.m.bin(c, Bin::And, w, per_part);
        let is_last = self.s.m.cmp(c, pred::EQ, i, per_part);
        let second = k(self, RECORD_WINDOWS_PER_PART - 2);
        let is_second = self.s.m.cmp(c, pred::EQ, i, second);
        let full = k(self, RECORD_WINDOW_BYTES);
        let last_bytes = k(self, record_window_bytes(RECORD_WINDOWS_PER_PART - 1));
        let second_bytes = k(self, record_window_bytes(RECORD_WINDOWS_PER_PART - 2));
        let room = self.s.m.select(c, is_second, second_bytes, full);
        let room = self.s.m.select(c, is_last, last_bytes, room);
        // A base in the last window's 64 short bytes is outside it.
        let inside = self.s.m.cmp(c, pred::IULE, base, room);
        let room = self.s.m.bin(c, Bin::Sub, room, base);
        let whole = self.s.m.cmp(c, pred::IULE, size, room);
        let whole = self.s.m.bin(c, Bin::And, whole, inside);
        let ours = self.s.m.cmp(c, pred::EQ, tag, check);
        let ours = self.s.m.bin(c, Bin::And, ours, tagged);
        // Inside the table's 2^37 bytes when neither arena's.
        let windows = k(self, RECORD_WINDOWS_TABLE);
        let in_table = self.s.m.cmp(c, pred::IULT, w, windows);
        let in_table = self.s.m.bin(c, Bin::And, in_table, held);
        let placed = self.s.m.bin(c, Bin::Or, home, ring);
        let placed = self.s.m.bin(c, Bin::Or, placed, in_table);
        let ok = self.s.m.bin(c, Bin::And, ours, whole);
        let ok = self.s.m.bin(c, Bin::And, ok, placed);
        let not_dynamic = self.s.m.bin(c, Bin::Xor, dynamic, t);
        let ok = self.s.m.bin(c, Bin::And, ok, not_dynamic);
        let first_slot = self.s.m.select(c, ring, ring0, table0);
        let first_slot = self.s.m.select(c, home, home0, first_slot);
        let window = self.s.m.bin(c, Bin::Add, first_slot, w);
        // Not read by record (no record, not whole in a window, no window,
        // or a dynamic table): the view at its slot, which the host makes
        // for exactly these (`record_windows::route`, the same rules),
        // bounded by its own descriptor.
        let fallback = self.heap_index(load, first, false)?;
        let slot = self.s.m.select(c, ok, window, fallback);
        let all = k(self, u32::MAX);
        let bytes = self.s.m.select(c, ok, size, all);
        let base = self.s.m.select(c, ok, base, zero);
        let h = self.s.heap_handle(c, slot, false, false, (11, 0));
        // For reads by index of a structured view: the window alone (the
        // null slot where not read by record) and the slot alone (the null
        // slot where read by record), each read with its own kind
        // (`p_indexed`): the host's slot view is structured there, and a raw
        // read of it is not the read the program's own lowering makes.
        let limit = crate::emit::shader::view_heap_limit();
        let null = k(self, if limit == 0 { u32::MAX } else { limit });
        let window_only = self.s.m.select(c, ok, window, null);
        let slot_only = self.s.m.select(c, ok, null, fallback);
        // Verifying (main, after run 831): whether the host made the view's
        // slot for this record at the draw (its check at the title slot's
        // mark, `record_windows::verify::mark`); where not, the slot read
        // beside the window's is the null slot's (a slot never made, or
        // made for another record, may hold anything: 827 and 831 hung).
        let (made, verify_slot, mark) = if record_buffers_verify() {
            // The marks: their own buffer in system memory the host writes,
            // only read here.
            let marks = self.s.root_uav_handle(crate::emit::SLOT_RECORD_MARKS);
            let two = k(self, 2);
            let at = self.s.m.bin(c, Bin::Shl, title_slot, two);
            let mark = self.load_dword(marks, at);
            let made = self.s.m.cmp(c, pred::EQ, mark, check);
            // Not read by record: the slot as without verifying.
            let gated = self.s.m.select(c, made, fallback, null);
            (made, self.s.m.select(c, ok, gated, fallback), mark)
        } else {
            (t, fallback, zero)
        };
        // Verifying (main, after run 841: the card never reads through a
        // window where the host routes it so): the rules one by one, and
        // what the card read to decide them, for `p_verify`'s dump.
        let rules = [
            tagged,
            self.s.m.cmp(c, pred::EQ, tag, check),
            whole,
            held,
            in_table,
            placed,
            not_dynamic,
            ok,
        ];
        let flag = |l: &mut Self, b: V, n: u32| {
            let one = k(l, 1);
            let zero = k(l, 0);
            let x = l.s.m.select(c, b, one, zero);
            let s = k(l, n);
            l.s.m.bin(c, Bin::Shl, x, s)
        };
        let mut flags = zero;
        for (n, &b) in rules.iter().chain([home, ring, dynamic].iter()).enumerate() {
            let f = flag(self, b, n as u32);
            flags = self.s.m.bin(c, Bin::Or, flags, f);
        }
        let dump = [
            d0,
            d1,
            d2,
            d3,
            lo,
            hi_stride,
            size,
            tag,
            check,
            mark,
            title_slot,
            table0,
            home0,
            home_lo,
            home_end,
            ring0,
            ring_lo,
            ring_end,
            dynamic_from,
            bitmap_slot,
            first_word,
            last_word,
            first_page,
            last_page,
            w,
            window_base,
            room,
            fallback,
            window,
            flags,
            k(self, 0x5645_5246),
            null,
        ];
        Ok(PView {
            h,
            base,
            bytes,
            split: Some(Split {
                ok,
                window_only,
                slot_only,
                lo,
                hi,
                home,
                made,
                verify_slot,
                rules,
                dump,
            }),
        })
    }

    /// Dword 0 of raw buffer `h` at byte `at`.
    fn load_dword(&mut self, h: V, at: V) -> V {
        let c = self.cur;
        let iu = self.s.m.undef(self.s.t.i32);
        let mask = self.s.m.i8(1);
        let align = self.s.m.i32(4);
        let r = self.s.op(
            c,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            self.s.t.res_ret,
            139,
            &[h, at, iu, mask, align],
        );
        let x = self.s.m.extract(c, r, 0);
        self.as_int(x)
    }

    /// Dwords 0-3 of raw buffer `h` at byte `at` (a uniform read).
    fn load_dwords(&mut self, h: V, at: V) -> [V; 4] {
        let c = self.cur;
        let iu = self.s.m.undef(self.s.t.i32);
        let mask = self.s.m.i8(0xF);
        let align = self.s.m.i32(4);
        let r = self.s.op(
            c,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            self.s.t.res_ret,
            139,
            &[h, at, iu, mask, align],
        );
        [0, 1, 2, 3].map(|k| {
            let x = self.s.m.extract(c, r, k);
            self.as_int(x)
        })
    }

    /// Dword `k` of the per-draw parameters (`t<SLOT_ROOT_PARAMS>`).
    pub(super) fn root_param(&mut self, k: u32) -> V {
        let c = self.cur;
        let i32t = self.s.t.i32;
        let params = self
            .s
            .root_srv_handle(crate::emit::shader::SLOT_ROOT_PARAMS);
        let byte = self.s.m.i32(4 * k);
        let iu = self.s.m.undef(i32t);
        let one = self.s.m.i8(1);
        let align = self.s.m.i32(4);
        let r = self.s.op(
            c,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            self.s.t.res_ret,
            139,
            &[params, byte, iu, one, align],
        );
        let word = self.s.m.extract(c, r, 0);
        self.as_int(word)
    }
}
