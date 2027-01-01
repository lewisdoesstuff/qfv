//! `ExecuteIndirect`: signatures as the recorder's kinds, the arguments'
//! range, and which calls may skip the clamp of their count.

use super::*;

/// Wave H2c: 4-entry TLS resolve cache for `ExecuteIndirect` (`args` + `count`
/// buffers, ~9,000 resolves/frame) keyed by `AddrTable::seq()`, avoiding two
/// binary searches per indirect draw/dispatch.
#[derive(Clone, Copy)]
pub(super) struct IndirectAddrEntry {
    seq: u64,
    lo: u64,
    hi: u64,
    base_card: u64,
    pub(super) buffer: vk::Buffer,
    base_offset: u64,
}

impl IndirectAddrEntry {
    const EMPTY: Self = Self {
        seq: 0,
        lo: 0,
        hi: 0,
        base_card: 0,
        buffer: vk::Buffer::null(),
        base_offset: 0,
    };
}

std::thread_local! {
    /// The entries, each in a cell of its own (a look copies the one it finds,
    /// not all of them), and the place of the next.
    static INDIRECT_ADDR_CACHE: [std::cell::Cell<IndirectAddrEntry>; 4] =
        const { [const { std::cell::Cell::new(IndirectAddrEntry::EMPTY) }; 4] };
    static INDIRECT_ADDR_NEXT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[inline]
fn resolve_indirect(
    b: &Backend,
    snap: &mut std::sync::Arc<AddrTable>,
    address: u64,
    len: u64,
) -> Result<(vk::DeviceAddress, vk::Buffer, u64), ()> {
    let end = address.saturating_add(len);
    let seq = snap.seq();
    if let Ok(Some(hit)) = INDIRECT_ADDR_CACHE.try_with(|c| {
        c.iter()
            .map(std::cell::Cell::get)
            .find(|e| e.seq == seq && address >= e.lo && end <= e.hi)
            .map(|e| {
                let delta = address - e.lo;
                (e.base_card + delta, e.buffer, e.base_offset + delta)
            })
    }) {
        return Ok(hit);
    }
    if let Ok((r, lo, hi, base_card)) = snap.resolve_with_bounds(address, len) {
        let base_offset = r.offset.saturating_sub(address - lo);
        let _ = INDIRECT_ADDR_CACHE.try_with(|c| {
            let next = INDIRECT_ADDR_NEXT.get();
            INDIRECT_ADDR_NEXT.set(next.wrapping_add(1));
            c[next & 3].set(IndirectAddrEntry {
                seq,
                lo,
                hi,
                base_card,
                buffer: r.buffer,
                base_offset,
            });
        });
        return Ok((r.address, r.buffer, r.offset));
    }
    let r = b.resolve(snap, address, Some(len)).map_err(|_| ())?;
    Ok((r.address, r.buffer, r.offset))
}

// ---- pure helpers ---------------------------------------------------------

/// The [`Indirect`] kind a command signature runs as: exactly one argument, of
/// type draw (0), indexed draw (1), dispatch (2), mesh dispatch (10) or the
/// console's single dispatch (105), at a stride that holds it. `None` for a
/// signature that changes root arguments (constants, views) or has more than
/// one argument.
pub(crate) fn indirect_kind(stride: u32, args: &[[u32; 4]]) -> Option<Indirect> {
    let [one] = args else {
        return None;
    };
    let kind = match one[0] {
        0 => Indirect::Draw,
        1 => Indirect::DrawIndexed,
        2 => Indirect::Dispatch,
        10 => Indirect::DispatchMesh,
        105 => Indirect::DispatchSingle,
        _ => return None,
    };
    (stride >= kind.arg_bytes()).then_some(kind)
}

/// The bytes of the arguments buffer `max` commands at `stride` name, from the
/// first command's start to the end of the last one's arguments (the last
/// command needs no more than its arguments).
pub(crate) fn args_len(kind: Indirect, stride: u32, max: u32) -> u64 {
    u64::from(max.saturating_sub(1)) * u64::from(stride) + u64::from(kind.arg_bytes())
}

#[inline]
fn direct_indirect_draws() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_DIRECT_INDIRECT_DRAWS").as_deref() != Ok("0"))
}

/// Wave 38 (`VICTORY_VK_MESH_DIRECT`, on unless `0`; lap-flippable with
/// `VICTORY_BENCH_AB=VICTORY_VK_MESH_DIRECT`): indirect mesh calls of
/// pipelines with no `ST_DS_…` stage read the title's records in place, as
/// before 69818f2a3. Off: every `DispatchMesh` goes through the clamp, as in
/// 295ac0f99.
#[inline]
pub(in crate::vklist) fn mesh_direct_on() -> bool {
    crate::toggled!("VICTORY_VK_MESH_DIRECT", on)
}

/// The draw kinds that may skip the clamp and read the title's records in
/// place. `DispatchMesh` only when `mesh_direct` ([`mesh_direct_on`]), not
/// `yz_fix` (the pipeline has an `ST_DS_…` stage,
/// [`crate::pipeline::mesh_yz_fix`]) and not `audit`
/// ([`mesh_audit`](crate::vklist::mesh_audit): every mesh call is clamped and audited): the
/// console's mesh arguments are X only (Y and Z are ignored there; terrain's
/// `CS_CalcChunkOffsets` writes `(X, 0, 0, 0)` for `ST_DS_TerrainTransform`),
/// and Vulkan runs X·Y·Z groups, so a direct call of those runs none. The
/// clamp writes Y = Z = 1.
#[inline]
pub(super) fn direct_draw_kind(
    kind: Indirect,
    yz_fix: bool,
    mesh_direct: bool,
    audit: bool,
) -> bool {
    match kind {
        Indirect::Draw | Indirect::DrawIndexed => true,
        Indirect::DispatchMesh => mesh_direct && !yz_fix && !audit,
        Indirect::Dispatch | Indirect::DispatchSingle => false,
    }
}

#[inline]
fn direct_indirect_dispatch() -> bool {
    // Always on (runs 1800..2094 all ran it with zero TDRs; bare run 2097
    // proved it off adds +341k clamp barriers/10s and +17.0 ms/f GPU overhead).
    true
}

/// One indirect call, resolved (a draw or dispatch the recorder makes once the
/// draw state is bound).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Call {
    pub(in crate::vklist) kind: Indirect,
    pub(super) args: vk::DeviceAddress,
    pub(in crate::vklist) args_buf: (vk::Buffer, u64),
    pub(in crate::vklist) stride: u32,
    pub(in crate::vklist) max: u32,
    count_at: Option<vk::DeviceAddress>,
    pub(in crate::vklist) count_buf: Option<(vk::Buffer, u64)>,
    /// The title ranges the clamp reads (`VICTORY_VK_HOIST_RANGES`): the
    /// records, and the count.
    title_args: Range,
    title_count: Option<Range>,
    /// Always route through the clamp shader (never direct): used by
    /// `DispatchMeshX(..., indirect != 0, ...)` whose GPU argument is a single
    /// 4-byte `X` count that the clamp expands to `(X, 1, 1)`.
    force_clamp: bool,
}

impl Call {
    /// Whether it is an indirect mesh dispatch.
    pub(in crate::vklist) fn is_mesh(&self) -> bool {
        self.kind == Indirect::DispatchMesh
    }

    /// Whether the call must always be clamped (1D `DispatchMeshX` indirect).
    pub(in crate::vklist) fn forces_clamp(&self) -> bool {
        self.force_clamp
    }

    /// The recorder's call. `yz_fix`: an indirect mesh call whose records
    /// are X only (an `ST_DS_…` pipeline, [`crate::pipeline::mesh_yz_fix`]):
    /// clamped (Y = Z = 1), never direct. `audit`: a mesh call's tag under
    /// `VICTORY_VK_MESH_YZ_AUDIT` ([`mesh_audit`](crate::vklist::mesh_audit)): clamped and
    /// audited, never direct.
    pub(in crate::vklist) fn record(self, rec: &mut Recorder, yz_fix: bool, audit: Option<u64>) {
        let direct_draw = direct_indirect_draws()
            && direct_draw_kind(
                self.kind,
                yz_fix || self.force_clamp,
                self.kind == Indirect::DispatchMesh && mesh_direct_on(),
                audit.is_some(),
            );
        let direct_disp = direct_indirect_dispatch()
            && matches!(self.kind, Indirect::Dispatch | Indirect::DispatchSingle)
            && self.count_buf.is_none();
        if (direct_draw || direct_disp)
            && self.args_buf.1 % 4 == 0
            && self.count_buf.is_none_or(|(_, o)| o % 4 == 0)
        {
            rec.indirect_direct(
                self.kind,
                self.args_buf,
                self.stride,
                self.max,
                self.count_buf,
            );
        } else {
            // Hoisted unless a declared GPU write earlier in the list may
            // touch what the clamp reads (an inline clamp costs a barrier).
            let clear = rec.title_range_clear(self.title_args)
                && self.title_count.is_none_or(|c| rec.title_range_clear(c));
            rec.indirect_audited(
                self.kind,
                self.args,
                self.stride,
                self.max,
                self.count_at,
                clear,
                audit,
            );
        }
    }
}

impl Draw {
    /// A mesh dispatch (direct or indirect): the pipeline is a mesh one.
    pub(in crate::vklist) fn is_mesh(&self) -> bool {
        matches!(
            self,
            Draw::Mesh { .. }
                | Draw::Indirect(Call {
                    kind: Indirect::DispatchMesh,
                    ..
                })
        )
    }

    /// An indexed draw (direct or indirect): the index buffer is read.
    pub(in crate::vklist) fn is_indexed(&self) -> bool {
        matches!(
            self,
            Draw::Indexed { .. }
                | Draw::Indirect(Call {
                    kind: Indirect::DrawIndexed,
                    ..
                })
        )
    }
}
impl Side {
    /// Apply in retail order through the same tracking as the list methods.
    pub(crate) fn rage9_roots(
        &mut self,
        compute: bool,
        roots: &[(u32, u64)],
        tables: usize,
        slot: u32,
        values: &[u32],
    ) {
        let (handles, views) = roots.split_at(tables);
        for &(slot, handle) in handles {
            self.set_table(compute, slot, handle);
        }
        for &(slot, address) in views {
            self.set_view(compute, slot, address);
        }
        if !values.is_empty() {
            self.set_constants(compute, slot, values, 0);
        }
    }

    /// Single command, no count buffer. Reject before any recorder changes.
    pub(crate) fn rage9_indirect(
        &mut self,
        signature: This,
        arguments: This,
        offset: u64,
        compute: bool,
        root_slot: u32,
        values: &[u32],
        roots: &[(u32, u64)],
        tables: usize,
    ) -> bool {
        let sig_key = signature as usize;
        let arg_key = arguments as usize;
        let (kind, stride) = if let Some(hit) = self.draw_fp.get_sig(sig_key) {
            hit
        } else {
            let Some((stride, args)) = crate::signature::layout(signature) else {
                return false;
            };
            let Some(kind) = indirect_kind(stride, args) else {
                return false;
            };
            (kind, stride)
        };
        if !matches!(
            (compute, kind),
            (true, Indirect::Dispatch | Indirect::DispatchSingle) | (false, Indirect::DispatchMesh)
        ) {
            return false;
        }
        let (base, size, last_page) = if let Some(hit) = self.draw_fp.get_arg_buf(arg_key) {
            hit
        } else {
            let Some((ptr, size)) = crate::resource::buffer_bytes(arguments) else {
                return false;
            };
            (ptr as u64, size, u64::MAX)
        };
        let len = u64::from(kind.arg_bytes());
        if offset.checked_add(len).is_none_or(|end| end > size) {
            return false;
        }
        let Some(at) = base.checked_add(offset) else {
            return false;
        };
        if at % 4 != 0 {
            return false;
        }
        let Some(Parts { b, snap, rec, .. }) = self.parts() else {
            return false;
        };
        let Ok((args, buffer, off)) = resolve_indirect(b, snap, at, len) else {
            return false;
        };
        let title_args = Range::new(at, len);
        let page = if at >> 12 == (at + len - 1) >> 12 {
            at >> 12
        } else {
            u64::MAX
        };
        if page == u64::MAX || last_page != page || !rec.is_quiet() {
            rec.note_named_as(title_args, "indirect-args");
        }
        // All fallible checks precede root changes so a rejected call can replay.
        self.rage9_roots(compute, roots, tables, root_slot, values);
        self.draw_fp.put_sig(sig_key, kind, stride);
        if page != last_page || page == u64::MAX {
            self.draw_fp.put_arg_buf(arg_key, base, size, page);
        }
        self.record_indirect(Call {
            kind,
            args,
            args_buf: (buffer, off),
            stride,
            max: 1,
            count_at: None,
            count_buf: None,
            title_args,
            title_count: None,
            force_clamp: false,
        });
        true
    }

    // ---- ExecuteIndirect ---------------------------------------------------

    /// `ExecuteIndirect(signature, max, arguments, offset, count, count offset)`.
    pub(crate) fn execute_indirect(
        &mut self,
        signature: This,
        max: u32,
        arguments: This,
        offset: u64,
        count_buffer: This,
        count_offset: u64,
    ) {
        let sig_key = signature as usize;
        let (kind, stride) = if let Some(cached) = self.draw_fp.get_sig(sig_key) {
            self.pend.draw_fp[crate::vklist::draw_fastpath::FP_SIG_HIT] += 1;
            if crate::vklist::draw_fastpath::mode() == crate::vklist::draw_fastpath::Mode::Verify {
                let check = crate::signature::layout(signature)
                    .and_then(|(s, a)| indirect_kind(s, a).map(|k| (k, s)));
                if check != Some(cached) {
                    tracing::warn!(
                        cached = ?cached,
                        actual = ?check,
                        sig = sig_key,
                        "vk: draw_fastpath verify sig_cache mismatch"
                    );
                }
            }
            cached
        } else {
            self.pend.draw_fp[crate::vklist::draw_fastpath::FP_SIG_MISS] += 1;
            let Some((stride, args)) = crate::signature::layout(signature) else {
                bad(C::IndirectArgs, "no command signature");
                return;
            };
            let Some(kind) = indirect_kind(stride, args) else {
                bad(C::IndirectArgs, &format!("{args:?} at stride {stride}"));
                return;
            };
            self.draw_fp.put_sig(sig_key, kind, stride);
            (kind, stride)
        };
        if max == 0 {
            count(C::IndirectEmpty, 1);
            return;
        }
        let (call, arg_key, base, size, new_page) = {
            let arg_key = arguments as usize;
            let cached_arg = self.draw_fp.get_arg_buf(arg_key);
            if cached_arg.is_some() {
                self.pend.draw_fp[crate::vklist::draw_fastpath::FP_BUF_HIT] += 1;
            } else {
                self.pend.draw_fp[crate::vklist::draw_fastpath::FP_BUF_MISS] += 1;
            }
            let Some(Parts { b, snap, rec, .. }) = self.parts() else {
                return;
            };
            let len = args_len(kind, stride, max);
            let (base, size, last_page) = if let Some((base, size, page)) = cached_arg {
                if crate::vklist::draw_fastpath::mode()
                    == crate::vklist::draw_fastpath::Mode::Verify
                {
                    let actual =
                        crate::resource::buffer_bytes(arguments).map(|(p, s)| (p as u64, s));
                    if actual != Some((base, size)) {
                        tracing::warn!(
                            cached = ?(base, size),
                            actual = ?actual,
                            buf = arg_key,
                            "vk: draw_fastpath verify arg_buf_cache mismatch"
                        );
                    }
                }
                (base, size, page)
            } else {
                let Some((base, size)) = crate::resource::buffer_bytes(arguments) else {
                    bad(C::IndirectMisses, "the arguments are not in a buffer");
                    return;
                };
                (base as u64, size, u64::MAX)
            };
            if offset.checked_add(len).is_none_or(|end| end > size) {
                bad(C::IndirectMisses, "the arguments run past their buffer");
                return;
            }
            let args_at = base + offset;
            let Ok((args_va, args_buf, args_off)) = resolve_indirect(b, snap, args_at, len) else {
                bad(C::IndirectMisses, "the arguments are not known to the card");
                return;
            };
            let mut count_at = None;
            let mut count_buf = None;
            let mut counted = None;
            if !count_buffer.is_null() {
                let ok = crate::resource::buffer_bytes(count_buffer).filter(|&(_, size)| {
                    count_offset.checked_add(4).is_some_and(|end| end <= size)
                });
                let Some((cbase, _)) = ok else {
                    bad(C::IndirectMisses, "the count is not in a buffer");
                    return;
                };
                let at = cbase as u64 + count_offset;
                // The clamp reads the count with an aligned load.
                if at % 4 != 0 {
                    bad(C::Unaligned, "the count of an indirect execution");
                    return;
                }
                let Ok((c_va, c_buf, c_off)) = resolve_indirect(b, snap, at, 4) else {
                    bad(C::IndirectMisses, "the count is not known to the card");
                    return;
                };
                count_at = Some(c_va);
                count_buf = Some((c_buf, c_off));
                counted = Some(Range::new(at, 4));
            }
            // The ranges the clamp reads are named: the engine homes them.
            // Skip redundant `note_named_as` when the exact same 4 KiB page was
            // already noted on this open list with no intervening barrier/copy/reset.
            let first_page = args_at >> 12;
            let last_arg_page = args_at.saturating_add(len.saturating_sub(1)) >> 12;
            let same_page = rec.is_quiet() && first_page == last_page && last_arg_page == last_page;
            if !same_page {
                rec.note_named_as(Range::new(args_at, len), "indirect-args");
            }
            let new_page = if first_page == last_arg_page {
                first_page
            } else {
                u64::MAX
            };
            if let Some(range) = counted {
                rec.note_named_as(range, "indirect-count");
            }
            (
                Call {
                    kind,
                    args: args_va,
                    args_buf: (args_buf, args_off),
                    stride,
                    max,
                    count_at,
                    count_buf,
                    title_args: Range::new(args_at, len),
                    title_count: counted,
                    force_clamp: false,
                },
                arg_key,
                base,
                size,
                new_page,
            )
        };
        self.draw_fp.put_arg_buf(arg_key, base, size, new_page);
        self.record_indirect(call);
    }

    // Preserve list invalidation, residency, clamp and in-pass DGC routing.
    fn record_indirect(&mut self, call: Call) {
        count(C::Indirects, 1);
        match call.kind {
            Indirect::Dispatch | Indirect::DispatchSingle => {
                self.invalidate_draw_fastpath_why(crate::vklist::InvReason::Work);
                // (With the recording's own: a shared add a call.)
                self.pend.dispatches += 1;
                self.dispatch_as(|rec| call.record(rec, false, None));
            }
            _ => self.draw(Draw::Indirect(call)),
        }
    }

    /// `DispatchMeshX(x, flags, indirect, payload)` with `indirect != 0`:
    /// `indirect` is the GPU address of the 1D mesh group count (`X`, 4 bytes).
    /// Always routed through the clamp shader (`force_clamp = true`), which
    /// reads only `src.w[0]` (4 bytes) and writes `(min(x, MOST), 1, 1)` into
    /// a 12-byte `VkDrawMeshTasksIndirectCommandEXT` slot.
    pub(crate) fn dispatch_mesh_indirect(&mut self, indirect: u64) {
        self.invalidate_draw_fastpath();
        if indirect % 4 != 0 {
            bad(C::Unaligned, "DispatchMeshX indirect arguments");
            return;
        }
        let call = {
            let Some(Parts { b, snap, rec, .. }) = self.parts() else {
                return;
            };
            let Ok(r) = b.resolve(snap, indirect, Some(4)) else {
                bad(
                    C::IndirectMisses,
                    "DispatchMeshX indirect arguments are not known to the card",
                );
                return;
            };
            rec.note_named_as(Range::new(indirect, 4), "indirect-args");
            Call {
                kind: Indirect::DispatchMesh,
                args: r.address,
                args_buf: (r.buffer, r.offset),
                stride: Indirect::DispatchMesh.arg_bytes(),
                max: 1,
                count_at: None,
                count_buf: None,
                title_args: Range::new(indirect, 4),
                title_count: None,
                force_clamp: true,
            }
        };
        count(C::Indirects, 1);
        self.draw(Draw::Indirect(call));
    }
}
