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
        if !roots_k() || !slices().1 {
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
        j: u32,
        index: V,
        stride: u32,
        off: V,
        mask: V,
        count: u32,
    ) -> (V, V) {
        let c = self.cur;
        let size = self.s.m.i32(stride);
        let at = self.s.m.bin(c, Bin::Mul, index, size);
        let byte = self.s.m.bin(c, Bin::Add, at, off);
        let valid = self.p_bound(j, byte, Some((index, stride)), count);
        let byte = self.inside_or_zero(valid, byte);
        let h = self
            .s
            .root_srv_handle(crate::emit::shader::ROOT_SRV0 + j as u8);
        let iu = self.s.m.undef(self.s.t.i32);
        let align = self.s.m.i32(4);
        let r = self.s.op(
            c,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            self.s.t.res_ret,
            139,
            &[h, byte, iu, mask, align],
        );
        (r, valid)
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
    pub(super) fn p_bound(&mut self, j: u32, byte: V, by_index: Option<(V, u32)>, count: u32) -> V {
        let c = self.cur;
        let bytes = self.root_param(16 + j);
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
    pub(super) fn p_records(&mut self, j: u32, stride: u32) -> V {
        let bytes = self.root_param(16 + j);
        if stride > 1 {
            let size = self.s.m.i32(stride);
            self.s.m.bin(self.cur, Bin::UDiv, bytes, size)
        } else {
            bytes
        }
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
