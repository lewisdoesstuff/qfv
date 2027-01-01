//! Descriptor handles: where a resource's descriptor comes from (a root view, a table, the heap by an
//! index the program computes) and the host handle made of it.

use super::*;

/// Whether `VICTORY_SHADER_SLOT_BASE_PUSH` is enabled (default ON unless `=0`/`off`):
/// hoists `table_base >> shift` into the entry block for aligned `RootType::Table`,
/// `ResourceHeap`, and `SamplerHeap` descriptor loads so `(base + k) >> shift` becomes
/// `base_slot + (k >> shift)` (or just `base_slot` when `k == 0`) with zero CPU ABI change.
pub(crate) fn slot_base_push() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_SLOT_BASE_PUSH.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_SHADER_SLOT_BASE_PUSH").map_or(true, |v| {
            let v = v.trim();
            !(v == "0" || v.eq_ignore_ascii_case("off"))
        })
    })
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`slot_base_push`], for its thread only.
    pub(crate) static TEST_SLOT_BASE_PUSH: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

impl<'a> Lower<'a> {
    /// The byte offset a buffer descriptor built around a root descriptor adds
    /// (constant and computed parts); none for other descriptors.
    pub(super) fn built_offset(&mut self, src: &Source) -> Result<(u32, Option<V>), Why> {
        match src {
            Source::Built { address, .. } => {
                let mut x = match address.dynamic {
                    Some(v) => Some(self.i32_of(v)?),
                    None => None,
                };
                if let Some(bias) = self.root_bias(address.param) {
                    x = Some(match x {
                        Some(d) => self.s.m.bin(self.cur, Bin::Add, d, bias),
                        None => bias,
                    });
                }
                Ok((address.offset, x))
            }
            _ => Ok((0, None)),
        }
    }

    /// For a root view the host binds as a raw view that may begin before
    /// the title's address (`shader.rs` `USER_VIEW_BIAS`): the bytes to add
    /// to offsets through it. Every root UAV, and the root SRVs of programs
    /// with a spilled user-data table (the others keep the views they
    /// have).
    pub(super) fn root_bias(&mut self, param: usize) -> Option<V> {
        use crate::emit::shader::USER_VIEW_BIAS;
        let rp = *self.x.native.layout.get(param)?;
        if rp.root != RootType::Descriptor {
            return None;
        }
        let kind = self
            .x
            .native
            .used
            .iter()
            .find(|u| u.user_data == rp.user_data)
            .map(|u| u.kind);
        let biased = match kind {
            Some(ResourceType::Uav) => true,
            Some(ResourceType::Srv) => crate::spill::is_spilled(self.x.native),
            _ => false,
        };
        biased.then(|| self.host_word(RootType::Other(USER_VIEW_BIAS), rp.slot, 0))
    }

    /// The used-resource entry a descriptor loaded from a table falls in.
    pub(super) fn used_kind(&self, src: &Source) -> Option<&'a UsedResource> {
        if let Source::Phi { args, .. } | Source::Select { args, .. } | Source::Lanes { args, .. } =
            src
        {
            return self.used_kind(args.first()?);
        }
        if let Source::LanePhi { args, .. } = src {
            return args.iter().flatten().find_map(|a| self.used_kind(a));
        }
        if let Source::Built { address, .. } = src {
            let rp = self.x.native.layout.get(address.param)?;
            return self
                .x
                .native
                .used
                .iter()
                .find(|u| u.root == RootType::Descriptor && u.user_data == rp.user_data);
        }
        let (Source::Loaded { load, first } | Source::Fetched { load, first }) = src else {
            return None;
        };
        let a = self.scalar.get(load)?;
        let rp = self.x.native.layout.get(a.param)?;
        if rp.root != RootType::Table {
            return None;
        }
        let dword = (a.offset / 4) + u32::from(*first);
        self.x
            .native
            .used
            .iter()
            .filter(|u| {
                u.root == RootType::Table
                    && u.user_data == rp.user_data
                    && u.table_offset_dwords <= dword
            })
            .max_by_key(|u| u.table_offset_dwords)
    }

    /// A handle for the descriptor `src` read at `site`.
    pub(super) fn handle(
        &mut self,
        site: Site,
        src: &Source,
        sampler: bool,
        props: (u32, u32),
    ) -> Result<V, Why> {
        match src {
            Source::Loaded { load, first } => {
                let key = (self.cur, *load, *first, sampler, props);
                if let Some(&h) = self.handles.get(&key) {
                    return Ok(h);
                }
                let index = self.heap_index(*load, *first, sampler)?;
                // A waterfall loop's load at the first lane's offset reads
                // each lane's own entry (see `resource::Waterfall`).
                let per_lane = self.x.res.waterfall.loads.contains(load);
                let h = self
                    .s
                    .heap_handle(self.cur, index, sampler, per_lane, props);
                self.handles.insert(key, h);
                Ok(h)
            }
            Source::Constant(words) if sampler => {
                let words: [u32; 4] = words
                    .get(..4)
                    .and_then(|w| w.try_into().ok())
                    .ok_or("a sampler constant")?;
                let comparison = props.0 & 0x8000 != 0;
                // Without `VICTORY_SAMPLER_CMP_SLOTS`: one slot per words, as
                // before upstream #1477 (a comparison use makes it a
                // comparison sampler for every use).
                let apart = crate::emit::sampler::cmp_slots();
                let slot = self.samplers.iter().enumerate().position(|(n, w)| {
                    *w == words && (!apart || (self.s.cmp_samplers >> n & 1 != 0) == comparison)
                });
                if let (Some(n), false, true) = (slot, apart, comparison) {
                    self.s.cmp_samplers |= 1 << n;
                }
                let n = match slot {
                    Some(n) => n,
                    None => {
                        let n = self.samplers.len();
                        if n >= u64::BITS as usize {
                            return Err("more than 64 immediate sampler slots");
                        }
                        self.samplers.push(words);
                        self.s.cmp_samplers |= u64::from(comparison) << n;
                        n
                    }
                };
                Ok(self.s.sampler_handle(self.cur, n as u32))
            }
            Source::Constant(_) => Err("a constant resource descriptor"),
            Source::Built { address, .. } => {
                let rp = *self
                    .x
                    .native
                    .layout
                    .get(address.param)
                    .ok_or("a descriptor built around a table in the code")?;
                let kind = self
                    .x
                    .native
                    .used
                    .iter()
                    .find(|u| u.user_data == rp.user_data)
                    .map(|u| u.kind);
                match (rp.root, kind, props.0) {
                    (RootType::Descriptor, Some(ResourceType::Cbv) | None, 13) => {
                        Ok(self.s.root_cbv_handle(rp.slot))
                    }
                    (RootType::Descriptor, Some(ResourceType::Srv), 11) => {
                        Ok(self.s.root_srv_handle(rp.slot))
                    }
                    // A root UAV: a raw buffer whether the access reads
                    // (11) or writes (11 with the UAV bit). Indexed
                    // accesses reach here as raw ones at index times the
                    // entry's stride (`buffer`).
                    (RootType::Descriptor, Some(ResourceType::Uav), 11 | 0x100b) => {
                        Ok(self.s.root_uav_handle(rp.slot))
                    }
                    (RootType::Descriptor, Some(ResourceType::Srv), 0x100b) => {
                        Err("a write through a root SRV")
                    }
                    _ => Err("a typed root view"),
                }
            }
            Source::Phi { block, args } => {
                let _ = site;
                let mut words = Vec::new();
                if sampler && constant_samplers(args, 8, &mut words) {
                    return self.sampler_choice(*block, args, words, props);
                }
                let phi = self.descriptor_phi(*block, args, sampler, 8, None)?;
                Ok(self.s.heap_handle(self.cur, phi, sampler, false, props))
            }
            Source::Select { scc, args } => {
                // The heap index of each choice, picked by SCC (uniform).
                let [
                    Source::Loaded { load: a, first: fa },
                    Source::Loaded { load: b, first: fb },
                ] = args[..]
                else {
                    return Err("a descriptor chosen by a condition");
                };
                let cond = match self.get(*scc)? {
                    Val::Bit(x) => x,
                    _ => return Err("SCC without a value"),
                };
                let set = self.heap_index(a, fa, sampler)?;
                let clear = self.heap_index(b, fb, sampler)?;
                let index = self.s.m.select(self.cur, cond, set, clear);
                Ok(self.s.heap_handle(self.cur, index, sampler, false, props))
            }
            Source::Fetched { .. } | Source::Lanes { .. } | Source::LanePhi { .. } => {
                // A descriptor each lane has its own of (a waterfall loop
                // reads it from the first active lane): each lane's heap
                // index, non-uniform.
                let index = self.lane_heap_index(src, sampler)?;
                Ok(self.s.heap_handle(self.cur, index, sampler, true, props))
            }
        }
    }

    /// The heap index a descriptor phi picks. Each predecessor computes its
    /// heap index at its end and the join picks one with a phi; a
    /// predecessor whose descriptor is itself chosen by control flow (a
    /// phi of an earlier join, which dominates it) gives that join's phi,
    /// at most `depth` joins deep. With `consts` (immediate samplers and
    /// their registers), an immediate sampler's arm gives its register.
    pub(super) fn descriptor_phi(
        &mut self,
        block: usize,
        args: &[Source],
        sampler: bool,
        depth: u32,
        consts: Option<(&[[u32; 4]], &[u32])>,
    ) -> Result<V, Why> {
        const WHY: Why = "a descriptor chosen by control flow";
        if let Some(x) = self.turn_join(block, |l| {
            l.descriptor_phi(block, args, sampler, depth, consts)
        }) {
            return x;
        }
        let p = self.x.p;
        let mut incoming = Vec::new();
        for (n, (&q, arg)) in p.blocks[block].preds.iter().zip(args).enumerate() {
            if self.block[q].is_none() {
                continue;
            }
            if self.turn_edge(n, block).is_some() {
                return Err(WHY);
            }
            let tail = self.tail[q].ok_or(WHY)?;
            let at = self.edges.get(&(q, block)).copied().unwrap_or(tail);
            let index = match arg {
                Source::Loaded { load, first } => {
                    let here = std::mem::replace(&mut self.cur, at);
                    let index = self.heap_index(*load, *first, sampler);
                    self.cur = here;
                    index?
                }
                Source::Phi {
                    block: inner,
                    args: inner_args,
                } if depth > 0 => {
                    self.descriptor_phi(*inner, inner_args, sampler, depth - 1, consts)?
                }
                Source::Constant(w) => {
                    let (words, registers) = consts.ok_or(WHY)?;
                    let k = words.iter().position(|c| w.starts_with(c)).ok_or(WHY)?;
                    self.s.m.i32(registers[k])
                }
                _ => return Err(WHY),
            };
            incoming.push((index, at));
        }
        let join = self.block[block].ok_or(WHY)?;
        let phi = self.s.m.phi(join, self.s.t.i32);
        self.s.m.set_phi(phi, incoming);
        Ok(phi)
    }

    /// The bytes per element of the buffer view `src` names, if the program
    /// picks it from the view heap at an index it computes (root type
    /// `ResourceHeap`): read from the host's table by heap slot in the
    /// current block.
    pub(super) fn slot_stride(&mut self, src: &Source) -> Result<Option<V>, Why> {
        let Source::Loaded { load, first } = src else {
            return Ok(None);
        };
        let heap = self
            .scalar
            .get(load)
            .and_then(|a| self.x.native.layout.get(a.param))
            .is_some_and(|p| p.root == RootType::ResourceHeap);
        if !heap {
            return Ok(None);
        }
        let key = (self.cur, *load, *first);
        if let Some(&v) = self.strides.get(&key) {
            return Ok(Some(v));
        }
        let c = self.cur;
        let index = self.heap_index(*load, *first, false)?;
        // Inside the table whatever the index (lanes that do not run
        // compute one too): a root view has no bounds of its own.
        let last = self.s.m.i32(crate::emit::shader::SLOT_STRIDES_COUNT - 1);
        let i32t = self.s.t.i32;
        let slot = self
            .s
            .op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[index, last]);
        self.s.m.tag(slot, Tag::Clamp);
        let two = self.s.m.i32(2);
        let byte = self.s.m.bin(c, Bin::Shl, slot, two);
        // `VICTORY_VK_BINDLESS_VIEWS`: a view table entry's own stride.
        let byte = self.bindless_table_byte(index, byte, crate::emit::shader::VT_REC_STRIDE);
        let h = self.s.root_srv_handle(crate::emit::shader::SLOT_STRIDES);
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
        let v = self.as_int(f);
        self.strides.insert(key, v);
        Ok(Some(v))
    }

    /// The heap index of a descriptor that may differ between lanes,
    /// computed in the current block (or, chosen by control flow, at the
    /// join).
    pub(super) fn lane_heap_index(&mut self, src: &Source, sampler: bool) -> Result<V, Why> {
        match src {
            Source::Loaded { load, first } => self.heap_index(*load, *first, sampler),
            Source::Fetched { load, first } => self.fetched_index(*load, *first, sampler),
            Source::Lanes { mask, args } | Source::Select { scc: mask, args } => {
                let [a, b] = &args[..] else {
                    return Err("a descriptor chosen per lane");
                };
                let cond = if matches!(src, Source::Lanes { .. }) {
                    let &m = self
                        .x
                        .st
                        .masks
                        .get(mask)
                        .ok_or("a descriptor chosen per lane by an untracked mask")?;
                    self.boolean(m, self.cur)?
                } else {
                    match self.get(*mask)? {
                        Val::Bit(x) => x,
                        _ => return Err("SCC without a value"),
                    }
                };
                let set = self.lane_heap_index(a, sampler)?;
                let clear = self.lane_heap_index(b, sampler)?;
                Ok(self.s.m.select(self.cur, cond, set, clear))
            }
            Source::LanePhi { block, args } => {
                // Each predecessor computes its heap index at its end (what
                // it reads is there: the dwords are, on that edge); the join
                // picks the one of the edge the lane came by. An edge no
                // lane reading it takes gives index 0.
                if let Some(x) = self.turn_bit(Some(*block), |l| l.lane_heap_index(src, sampler)) {
                    return x;
                }
                let join =
                    self.block[*block].ok_or("a per-lane descriptor chosen by control flow")?;
                let brought = |l: &mut Self, n: usize, at: usize| match args.get(n) {
                    Some(Some(arg)) => {
                        let here = std::mem::replace(&mut l.cur, at);
                        let index = l.lane_heap_index(arg, sampler);
                        l.cur = here;
                        index
                    }
                    _ => Ok(l.s.m.i32(0)),
                };
                let mut incoming = Vec::new();
                for (n, &q) in self.x.p.blocks[*block].preds.iter().enumerate() {
                    if self.block[q].is_none() {
                        continue;
                    }
                    if let Some((k, first)) = self.turn_edge(n, *block) {
                        if first {
                            incoming.push(self.turn_joined(k, false, brought)?);
                        }
                        continue;
                    }
                    let tail =
                        self.tail[q].ok_or("a per-lane descriptor joined from a later block")?;
                    let at = self.edges.get(&(q, *block)).copied().unwrap_or(tail);
                    incoming.push((brought(self, n, at)?, at));
                }
                let phi = self.s.m.phi(join, self.s.t.i32);
                self.s.m.set_phi(phi, incoming);
                Ok(phi)
            }
            _ => Err("a per-lane descriptor from neither a heap load nor a choice of them"),
        }
    }

    /// The heap index of the descriptor at dword `first` of what the global
    /// load at `load` reads, in each lane: its address (base plus offsets)
    /// over the descriptor size.
    fn fetched_index(&mut self, load: Site, first: u8, sampler: bool) -> Result<V, Why> {
        const WHY: Why = "a per-lane descriptor load";
        let a = *self
            .scalar
            .get(&load)
            .ok_or("an untracked descriptor load")?;
        let root = self.x.native.layout.get(a.param).map(|p| p.root);
        match root {
            Some(RootType::Table | RootType::ResourceHeap | RootType::SamplerHeap) => {}
            _ => return Err("a descriptor outside the heaps"),
        }
        let li: &Inst = &self.x.p.blocks[load.0].insts[load.1];
        let Fields::Flat {
            addr: Some(Operand::Vector { reg, .. }),
            saddr,
            offset,
            ..
        } = li.fields
        else {
            return Err(WHY);
        };
        let c = self.cur;
        // The low dword of the address: SGPR base plus VGPR offset, or the
        // VGPR pair's low half (heap addresses fit in 32 bits).
        let mut at = self.i32_of(li.read(Reg::V(reg)).ok_or(WHY)?)?;
        if let Some(Operand::Scalar { code, .. }) = saddr
            && code != NULL
        {
            let base = self.i32_of(li.read(Reg::S(code)).ok_or(WHY)?)?;
            at = self.s.m.bin(c, Bin::Add, base, at);
        }
        let k = self
            .s
            .m
            .i32((offset as i32 as u32).wrapping_add(4 * u32::from(first)));
        at = self.s.m.bin(c, Bin::Add, at, k);
        let shift = self.s.m.i32(if sampler { 4 } else { 5 });
        let slot = self.s.m.bin(c, Bin::LShr, at, shift);
        // `VICTORY_VK_BINDLESS_VIEWS`: through the view table, as
        // [`Self::heap_index`] (in this block: the index is the lane's).
        if root != Some(RootType::SamplerHeap) && !sampler && bindless::views() {
            return Ok(self.bindless_index(slot));
        }
        // `VICTORY_RECORD_VIEWS` (R2 option (d)): by the record's key in
        // the record map, as [`Self::heap_index`].
        if root == Some(RootType::Table) && !sampler && record_views::on() {
            return Ok(self.record_view(slot, slot_view::FETCHED));
        }
        // `VICTORY_SLOT_VIEW`: through the host's table, as
        // [`Self::heap_index`] (a per-lane index is clamped to the table
        // like any other).
        if matches!(root, Some(RootType::ResourceHeap | RootType::Table))
            && !sampler
            && slot_view::on()
        {
            return Ok(self.slot_view(slot, slot_view::FETCHED));
        }
        Ok(slot)
    }

    /// The heap index of the descriptor at dword `first` of what the scalar
    /// load at `load` reads, computed in the current block.
    ///
    /// `VICTORY_RECORD_VIEWS`: computed once per load and dword, in the
    /// block the load's IR block ends in (it dominates every use of what
    /// the load read), so the record and map reads are not made again in
    /// each block that uses the view (a warm-up 5x slower, run 698).
    pub(super) fn heap_index(&mut self, load: Site, first: u8, sampler: bool) -> Result<V, Why> {
        let root = self
            .scalar
            .get(&load)
            .and_then(|a| self.x.native.layout.get(a.param))
            .map(|p| p.root);
        let table = root == Some(RootType::Table);
        // `VICTORY_VK_BINDLESS_VIEWS`: tables' and heap-picked views alike.
        let bindless =
            bindless::views() && matches!(root, Some(RootType::Table | RootType::ResourceHeap));
        if sampler || !(bindless || (table && record_views::on())) {
            return self.heap_index_here(load, first, sampler);
        }
        if let Some(index) = self.turn_load(load, |l| l.heap_index(load, first, sampler)) {
            return index;
        }
        // A table's view at a user-data address and a constant offset is
        // found once for the program, in the entry block (the user data is
        // read there), whichever loads read it.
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
            && let Some(&v) = self.record_view_entry.get(&key)
        {
            return Ok(v);
        }
        let whose = self.view_of(load);
        if let Some(&v) = self.record_view_at.get(&(load, first, whose)) {
            return Ok(v);
        }
        #[cfg(test)]
        {
            let heap = self
                .scalar
                .get(&load)
                .and_then(|a| self.x.native.layout.get(a.param))
                .is_some_and(|p| p.root == RootType::ResourceHeap);
            record_views::LOOKUPS.with(|n| {
                let mut v = n.get();
                v[if entry_key.is_some() {
                    0
                } else if heap {
                    2
                } else {
                    1
                }] += 1;
                n.set(v);
            });
        }
        let at = if entry_key.is_some() {
            self.s.entry
        } else {
            self.past(load.0).unwrap_or(self.cur)
        };
        let here = std::mem::replace(&mut self.cur, at);
        let index = self.heap_index_here(load, first, sampler);
        // (a guarded store may have split the block meanwhile: never here)
        self.cur = if at == here { self.cur } else { here };
        if let Ok(v) = index {
            self.record_view_at.insert((load, first, whose), v);
            if let Some(key) = entry_key {
                self.record_view_entry.insert(key, v);
            }
        }
        index
    }

    fn heap_index_here(&mut self, load: Site, first: u8, sampler: bool) -> Result<V, Why> {
        let shift_bits = if sampler { 4u32 } else { 5u32 };
        let (slot, root) =
            if let Some(hoisted) = self.descriptor_slot_hoisted(load, first, shift_bits)? {
                hoisted
            } else {
                let (addr, root) = self.descriptor_byte(load, first)?;
                let c = self.cur;
                let shift = self.s.m.i32(shift_bits);
                let slot = self.s.m.bin(c, Bin::LShr, addr, shift);
                (slot, root)
            };
        // `VICTORY_VK_BINDLESS_VIEWS` (T3.1): a view read through a table or
        // picked from the heap is found through the view table
        // (`lower/bindless.rs`).
        if matches!(root, Some(RootType::Table | RootType::ResourceHeap))
            && !sampler
            && bindless::views()
        {
            return Ok(self.bindless_index(slot));
        }
        // `VICTORY_RECORD_VIEWS` (R2 option (d), D1): a view read through a
        // table is found by its record's key in the record map; a table the
        // host made in dynamic slots is given as such; a record the map does
        // not hold reads SLOT_VIEW's table. Views picked from the heap stay
        // SLOT_VIEW's (their slots are not the per-draw tables that go
        // stale, and a lookup at each such load doubled the shaders' code).
        if root == Some(RootType::Table) && !sampler && record_views::on() {
            return Ok(self.record_view(slot, slot_view::TABLE));
        }
        // `VICTORY_SLOT_VIEW`: a view picked from the heap, or read through
        // a table, is found by the host index the host's table holds for its
        // slot (a table's slots are the title's, or the host's own dynamic
        // ones through a region of the table that names them as they are).
        if matches!(root, Some(RootType::ResourceHeap | RootType::Table))
            && !sampler
            && slot_view::on()
        {
            let site = if root == Some(RootType::Table) {
                slot_view::TABLE
            } else {
                slot_view::HEAP
            };
            return Ok(self.slot_view(slot, site));
        }
        Ok(slot)
    }

    /// The byte, in its heap, of the descriptor at dword `first` of what
    /// the scalar load at `load` reads (computed in the current block), and
    /// the root type the load's address comes from.
    pub(super) fn descriptor_byte(
        &mut self,
        load: Site,
        first: u8,
    ) -> Result<(V, Option<RootType>), Why> {
        let a = *self
            .scalar
            .get(&load)
            .ok_or("an untracked descriptor load")?;
        let root = self.x.native.layout.get(a.param).map(|p| p.root);
        match root {
            Some(RootType::Table | RootType::ResourceHeap | RootType::SamplerHeap) => {}
            _ => return Err("a descriptor outside the heaps"),
        }
        let li: &Inst = &self.x.p.blocks[load.0].insts[load.1];
        let Fields::Smem {
            base,
            offset,
            soffset,
            ..
        } = &li.fields
        else {
            return Err("a descriptor load");
        };
        let Operand::Scalar { code, .. } = *base else {
            return Err("a descriptor load");
        };
        let c = self.cur;
        let base = li.read(Reg::S(code)).ok_or("a descriptor load")?;
        let mut addr = self.i32_of(base)?;
        let k = self
            .s
            .m
            .i32((*offset as u32).wrapping_add(4 * u32::from(first)));
        addr = self.s.m.bin(c, Bin::Add, addr, k);
        if !matches!(soffset, Operand::Scalar { code: NULL, .. }) {
            let so = self.operand(li, soffset)?;
            addr = self.s.m.bin(c, Bin::Add, addr, so);
        }
        Ok((addr, root))
    }

    /// When [`slot_base_push`] is enabled and `load` indexes an aligned descriptor slot
    /// directly from a `RootType::Table`, `ResourceHeap`, or `SamplerHeap` push word with
    /// no dynamic `soffset` and a non-negative offset divisible by `1 << shift_bits`,
    /// hoists `base_bytes >> shift_bits` once into `self.s.entry` and returns
    /// `(base_slot + (k_bytes >> shift_bits), root)` (or just `(base_slot, root)` when
    /// `k_bytes == 0`), avoiding a redundant `LShr` at every descriptor access.
    fn descriptor_slot_hoisted(
        &mut self,
        load: Site,
        first: u8,
        shift_bits: u32,
    ) -> Result<Option<(V, Option<RootType>)>, Why> {
        if !slot_base_push() {
            return Ok(None);
        }
        let a = *self
            .scalar
            .get(&load)
            .ok_or("an untracked descriptor load")?;
        let root = self.x.native.layout.get(a.param).map(|p| p.root);
        match root {
            Some(RootType::Table | RootType::ResourceHeap | RootType::SamplerHeap) => {}
            _ => return Ok(None),
        }
        let li: &Inst = &self.x.p.blocks[load.0].insts[load.1];
        let Fields::Smem {
            base: Operand::Scalar { code, .. },
            offset,
            soffset: Operand::Scalar { code: NULL, .. },
            ..
        } = &li.fields
        else {
            return Ok(None);
        };
        let k_bytes = (*offset as u32).wrapping_add(4 * u32::from(first));
        let align_mask = (1u32 << shift_bits) - 1;
        // Require non-negative aligned byte offset so `(base + k) >> shift` equals
        // `(base >> shift) + (k >> shift)` without sign/wraparound discrepancy.
        if (k_bytes & align_mask) != 0 || (k_bytes as i32) < 0 {
            return Ok(None);
        }
        let Some(base_val) = li.read(Reg::S(*code)) else {
            return Ok(None);
        };
        let Some(&(param, dword)) = self.params.get(&base_val) else {
            return Ok(None);
        };
        let param_root = self.x.native.layout.get(param).map(|p| p.root);
        if !matches!(
            param_root,
            Some(RootType::Table | RootType::ResourceHeap | RootType::SamplerHeap)
        ) {
            return Ok(None);
        }
        let key = (param, dword, shift_bits);
        let base_slot = if let Some(&cached) = self.slot_bases.get(&key) {
            cached
        } else {
            let computed = if matches!(
                param_root,
                Some(RootType::ResourceHeap | RootType::SamplerHeap)
            ) {
                self.s.m.i32(0)
            } else {
                let base_v = match self.user(param, dword) {
                    Val::I32(v) => v,
                    _ => return Ok(None),
                };
                let e = self.s.entry;
                let shift_v = self.s.m.i32(shift_bits);
                self.s.m.bin(e, Bin::LShr, base_v, shift_v)
            };
            self.slot_bases.insert(key, computed);
            computed
        };
        let slot = if k_bytes == 0 {
            base_slot
        } else {
            let c = self.cur;
            let k_slot = self.s.m.i32(k_bytes >> shift_bits);
            self.s.m.bin(c, Bin::Add, base_slot, k_slot)
        };
        Ok(Some((slot, root)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slot_base_push_switch_respects_test_override() {
        assert!(slot_base_push());
        TEST_SLOT_BASE_PUSH.set(Some(false));
        assert!(!slot_base_push());
        TEST_SLOT_BASE_PUSH.set(Some(true));
        assert!(slot_base_push());
        TEST_SLOT_BASE_PUSH.set(None);
    }
}
