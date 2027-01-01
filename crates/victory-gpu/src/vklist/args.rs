//! A stage's arguments bound: user-data words, root views, special views and
//! the memory path, each resolved against the recording's address snapshot.

use super::*;

/// The stage's name as `pipeline::Shader` keeps it.
pub(super) fn stage_name(stage: Stage) -> &'static str {
    match stage {
        Stage::Vertex => "vertex",
        Stage::Pixel => "pixel",
        Stage::Geometry => "geometry",
        Stage::Mesh => "mesh",
        Stage::Compute => "compute",
        Stage::Amplification => "amplification",
    }
}

/// `[address, address + len)` on the card (`Backend::resolve` on the
/// recording's snapshot), or a counted miss; `None` for an empty range.
pub(super) fn resolve_view(
    b: &Backend,
    snap: &mut Arc<AddrTable>,
    address: u64,
    len: u64,
    home_cache: Option<&mut HomeCache>,
) -> Option<victory_vk::addr::Resolved> {
    if address == 0 || len == 0 {
        return None;
    }
    let res = match home_cache {
        Some(hc) => hc.resolve(b, snap, address, Some(len)),
        None => homes::resolve(b, snap, address, Some(len)),
    };
    match res {
        Ok(r) => Some(r),
        Err(_) => {
            count(C::ViewMisses, 1);
            None
        }
    }
}

/// What a stage's arguments are read from.
pub(super) struct Args<'a> {
    pub(super) b: &'static Backend,
    /// The title's root array of the stage's bind point.
    pub(super) roots: &'a [Root],
    pub(super) heaps: &'a [usize; 2],
    /// Cached `[start, end)` byte ranges of `heaps` (populated on `set_heaps`).
    pub(super) heap_ranges: [(u64, u64); 2],
    pub(super) bind: Bind,
    /// T2.7: set when a stage's binding found something it could not
    /// resolve (a table outside the heaps, a buffer view or a root view
    /// with no address): what it gave may differ at the next bind with the
    /// same roots, so that stage is not kept ([`BindMemo`]).
    pub(super) missed: std::cell::Cell<bool>,
    /// The root views of the stage that lie in no known title buffer: it is
    /// kept while that is so ([`Unknown`]).
    pub(super) unknown: std::cell::Cell<Unknown>,
    /// Room for the stage's user-data words.
    pub(super) words: &'a mut Words,
    /// Per-recording resolved root-view slot cache (`VICTORY_VK_VIEW_SLOT_CACHE`).
    pub(super) view_cache: Option<&'a mut ViewSlotCache>,
    /// Per-`Side` home cache (when `VICTORY_VK_ROOT_HOMES` is on).
    pub(super) home_cache: Option<&'a mut HomeCache>,
    /// The recording's [`Side::tagged`].
    pub(super) tagged: bool,
    /// Wave 12B: the recording's [`record_opt_on`] (the shader's
    /// [`StageFacts`] are read, not its translation walked).
    pub(super) opt: bool,
    /// Wave 28A: the recording's [`w28a_rec_opt`] (root views from
    /// [`StageFacts::views`]).
    pub(super) w28a: bool,
    /// Binds that took a stage's plan ([`W28A_PLAN_BINDS`]).
    pub(super) planned: std::cell::Cell<u64>,
    /// The recording's [`Side::arg_counts`].
    pub(super) counts: &'a ArgCounts,
}

/// What the binds of a recording found not as the title should have set it, by
/// place in [`ARG_C`]: added to the shared counters once a recording
/// ([`Side::flush_counts`]). (Each was a shared add a stage or view, from every
/// recording thread.)
pub(super) type ArgCounts = std::cell::Cell<[u32; ARG_C.len()]>;

pub(super) const ARG_C: [C; 6] = [
    C::UnsetArgs,
    C::OutsideHeaps,
    C::NoAddress,
    C::UnknownHost,
    C::UnsetViews,
    C::ViewMisses,
];
const UNSET_VIEWS: usize = 4;
const VIEW_MISSES: usize = 5;

/// Adds `n` to place `at` of `counts`.
fn add_arg(counts: &ArgCounts, at: usize, n: u32) {
    let mut c = counts.get();
    c[at] = c[at].saturating_add(n);
    counts.set(c);
}

/// Wave 39: `note_unwritten_tables` is diagnostic-only (allocated a Vec +
/// `kind_at` per stage per draw, 73M+ hits). Off by default; set
/// `VICTORY_VK_LATE_TABLES=1` to enable.
pub(super) fn late_tables_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_LATE_TABLES").as_deref() == Ok("1"))
}

impl Args<'_> {
    /// The start of the bound heap that holds `handle` (fast path via cached
    /// `[start, end)` ranges from `set_heaps`, zero COM pointer dereference).
    #[inline]
    pub(super) fn heap_start_in(ranges: [(u64, u64); 2], handle: u64) -> Option<u64> {
        let (s0, e0) = ranges[0];
        if handle >= s0 && handle < e0 {
            return Some(s0);
        }
        let (s1, e1) = ranges[1];
        if handle >= s1 && handle < e1 {
            return Some(s1);
        }
        None
    }

    /// The title address of the buffer view the descriptor at `entry`
    /// holds (`victory_decode::view`, as P3 wrote it into the vk heap).
    pub(super) fn buffer_address(entry: u64) -> Option<u64> {
        let view = crate::descriptor::view(entry)?;
        let buffer_base =
            |r: usize| crate::resource::buffer_bytes(r as This).map(|(base, _)| base as u64);
        match crate::vkdesc::plan(&view, buffer_base) {
            crate::vkdesc::Plan::Buffer { address, .. } => Some(address),
            _ => None,
        }
    }

    /// r1q, observe-only since Neon's review (12-03: a slot the title wrote
    /// after the last Execute reads "never written" at Draw though H08 will
    /// sync it at the next Execute; the card reads descriptors when it runs,
    /// not at record): each descriptor table the stage reads (its
    /// `RootType::Table` user data) whose first [`TABLE_LOOK`] slots the
    /// mirror never wrote is counted, and the first 32 are said with how many
    /// of those slots hold a record in the title's own heap now (read through
    /// the memory engine, never a fault). Nothing is mirrored or skipped here.
    fn note_unwritten_tables(&self, host: &HostShader) {
        if !late_tables_on() {
            return;
        }
        let mut seen: Vec<u8> = Vec::new();
        for u in host.user_data.iter().filter(|u| u.root == RootType::Table) {
            if seen.contains(&u.slot) {
                continue;
            }
            seen.push(u.slot);
            let Some(&Root::Table(handle)) = self.roots.get(usize::from(u.slot)) else {
                continue;
            };
            let Some((heap_start, base)) = view_table(self.heaps, handle) else {
                continue;
            };
            let unwritten = |s: u32| crate::vkdesc::kind_at(s).is_none();
            if !(base..base.saturating_add(TABLE_LOOK)).all(unwritten) {
                continue;
            }
            count(C::LateTables, 1);
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Relaxed) < 32 {
                let records = (base..base.saturating_add(TABLE_LOOK))
                    .filter(|&s| {
                        title_record(heap_start, s).is_some_and(|r| r.iter().any(|&b| b != 0))
                    })
                    .count();
                tracing::warn!(
                    root = u.slot,
                    slot = base,
                    title_records = records,
                    frame = crate::frame::current(),
                    "vk: at Draw, a bound descriptor table the mirror has not written (r1q; the first 32; the sync at Execute may still)"
                );
            }
        }
    }

    /// Counts what a stage's user-data gather did not find as the title should
    /// have set it.
    #[inline]
    pub(super) fn note_missing_counts(
        counts: &ArgCounts,
        missed: &std::cell::Cell<bool>,
        unset: u32,
        outside: u32,
        no_address: u32,
        unknown: u32,
    ) {
        if unset | outside | no_address | unknown == 0 {
            return;
        }
        let found = [unset, outside, no_address, unknown];
        for (at, n) in found.into_iter().enumerate() {
            add_arg(counts, at, n);
        }
        // (Unset arguments follow from the roots: not a miss.)
        if outside != 0 || no_address != 0 || unknown != 0 {
            missed.set(true);
        }
    }

    /// Counts what `words` did not find as the title should have set it.
    #[inline]
    pub(super) fn note_missing_into(
        counts: &ArgCounts,
        missed: &std::cell::Cell<bool>,
        words: &Words,
    ) {
        Self::note_missing_counts(
            counts,
            missed,
            words.unset,
            words.outside,
            words.no_address,
            words.unknown,
        );
    }

    /// Gives the recorder everything a stage reads from the title's
    /// arguments: its user-data words, then its root views. `Err` skips the
    /// draw or dispatch; nothing was given to the recorder then.
    pub(super) fn bind_stage(
        &mut self,
        snap: &mut Arc<AddrTable>,
        rec: &mut Recorder,
        stage: Stage,
        shader: &Shader,
        layout: &RootLayout,
    ) -> Result<(), Skip> {
        let Some(t) = shader.translated() else {
            return Err(Skip::Refused);
        };
        let host = &t.host;
        let facts = if self.opt { shader.vk_facts() } else { None };
        // vk-lead 12-03: title memory by address (`vk_mempath`), and what the
        // root arguments name of it.
        let mut named = Vec::new();
        let memory = if facts.map_or_else(|| uses_memory(host), |f| f.uses_memory) {
            if !crate::vk_mempath::on() {
                return Err(Skip::MemoryPath);
            }
            named = crate::vk_mempath::named_addresses(self.roots);
            crate::vk_mempath::name_for_directory(snap, &named);
            Some(crate::vk_mempath::ready(self.b, snap).ok_or(Skip::MemoryPath)?)
            // (`ready` may bind arenas into `snap`: mp3b.)
        } else {
            None
        };
        // Wave 28A: the plan of a stage with only title root views (and the
        // strides table) passes `host_views` whatever the switches.
        let plan = if self.w28a { facts } else { None };
        if !plan.is_some_and(|f| f.plain_views) {
            host_views(host, memory.is_some())?;
        }
        self.note_unwritten_tables(host);
        if self.tagged {
            // Run 1117: a fault report names the call's shader (for a draw,
            // its last bound stage's). Card time (12-04) charges by it too.
            let tag = u64::from_str_radix(&shader.hash, 16).unwrap_or(0);
            rec.tag_calls(tag);
            if victory_vk::list::card_time::on() {
                victory_vk::list::card_time::name_with(tag, || shader.program_name());
            }
        }
        let heap_ranges = self.heap_ranges;
        user_words_by(
            self.words,
            &host.user_data,
            facts.map(|f| &f.runs[..]),
            layout.user_data_words as usize,
            self.roots,
            |h| Self::heap_start_in(heap_ranges, h),
            Self::buffer_address,
            memory.map(|m| m.base),
        )?;
        Self::note_missing_into(self.counts, &self.missed, self.words);
        rec.set_user_data(self.bind, stage, 0, &self.words.words);
        if let Some(f) = plan {
            // Wave 28A: the shader's root views as found once: a title root
            // view goes straight to `bind_view` with its bias; the others
            // take the same tests as below.
            self.planned.set(self.planned.get() + 1);
            for v in f.views.iter() {
                let Some(index) = view_index(layout, v.slot, v.kind) else {
                    continue;
                };
                if v.special && self.bind_special(rec, stage, shader, index, v.slot, memory) {
                    continue;
                }
                self.bind_view(snap, rec, stage, index, v.slot, v.kind, v.biased, &|| {
                    shader.hash.as_str()
                });
            }
        } else {
            for (kind, slots) in view_slots(host) {
                for &slot in slots {
                    let Some(index) = view_index(layout, slot, kind) else {
                        continue;
                    };
                    if self.bind_special(rec, stage, shader, index, slot, memory) {
                        continue;
                    }
                    let biased = match facts {
                        Some(f) => f.biased(host, slot),
                        None => host
                            .user_data
                            .iter()
                            .any(|u| u.slot == slot && u.root == RootType::Other(USER_VIEW_BIAS)),
                    };
                    let hash = || shader.hash.as_str();
                    self.bind_view(snap, rec, stage, index, slot, kind, biased, &hash);
                }
            }
        }
        if memory.is_some() {
            // Phase 1 (vk-mem 12-03): what the root arguments point at is
            // named (backed and pushed before the list runs) and, for a
            // stage that stores, written (claimed after it).
            let windows = crate::vk_mempath::written_windows(snap, &named);
            // `VICTORY_VK_MEMORY_CLAIM=0` (diagnostic, main 12-03): name the
            // windows but don't claim them as GPU writes (D3D12 claims only
            // root UAVs); 8 MiB claims copy stale card bytes over the
            // title's CPU data.
            static CLAIM: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let claim = *CLAIM
                .get_or_init(|| std::env::var("VICTORY_VK_MEMORY_CLAIM").as_deref() != Ok("0"));
            for r in &windows {
                rec.note_named_as(*r, "root-window");
                if t.stores && claim {
                    rec.note_gpu_write_as(*r, "root-window");
                } else if t.stores {
                    // Written but not declared: later clamps stay inline.
                    rec.note_unknown_writer();
                }
            }
            if t.stores {
                crate::vk_mempath::count_named(&windows);
                crate::vk_mempath::say_named(&windows, &shader.hash);
            }
        }
        Ok(())
    }

    /// The root views `bind_stage` gives itself rather than from the root
    /// array: the memory path's directory and faults, a lifted ray query's
    /// TLAS, a host slot (records, verify counters, strides). True: given.
    fn bind_special(
        &self,
        rec: &mut Recorder,
        stage: Stage,
        shader: &Shader,
        index: u32,
        slot: u8,
        memory: Option<crate::vk_mempath::Ready>,
    ) -> bool {
        if let Some(m) = memory {
            if slot == victory_shader::emit::SLOT_MEMORY {
                rec.set_root_view_range(
                    self.bind,
                    stage,
                    index,
                    m.directory,
                    crate::vk_mempath::DIRECTORY_BYTES,
                );
                return true;
            }
            if slot == victory_shader::emit::SLOT_FAULTS {
                rec.set_root_view_range(
                    self.bind,
                    stage,
                    index,
                    m.faults,
                    crate::vk_mempath::FAULTS_BYTES,
                );
                return true;
            }
        }
        if crate::vkrt::is_tlas_slot(slot) && crate::vkrt::requested() {
            // A root SRV of a lifted ray query is the host TLAS device
            // address in the push block. Resolve the console TLAS VA
            // from the descriptor table slot named by `tlas_srvs`.
            let console_va = shader
                .tlas_srvs()
                .iter()
                .find(|&&(tlas_slot, _, _)| tlas_slot == slot)
                .and_then(|&(_, table_root, table_dword)| {
                    let Root::Table(table) = *self.roots.get(usize::from(table_root))? else {
                        return None;
                    };
                    let view = crate::descriptor::view(table + u64::from(table_dword) * 4)?;
                    match &view {
                        crate::descriptor::View::Shader(_, Some(d)) if d[1] == 11 => {
                            Some(u64::from(d[4]) | (u64::from(d[5]) << 32))
                        }
                        other => crate::descriptor::buffer_range(other).map(|(a, _)| a),
                    }
                })
                .unwrap_or(0);
            let host_va = crate::vkrt::tlas_address(console_va);
            static LOGGED: AtomicU64 = AtomicU64::new(0);
            if console_va != 0 {
                let n = LOGGED.fetch_add(1, Relaxed) + 1;
                if n.is_power_of_two() && n <= 4096 {
                    tracing::info!(
                        count = n,
                        slot,
                        console_va = %format_args!("{console_va:#x}"),
                        host_va = %format_args!("{host_va:#x}"),
                        shader = %shader.hash,
                        "vk RT: bound lifted ray-query TLAS root SRV"
                    );
                }
            }
            rec.set_root_view(self.bind, stage, index, host_va);
            return true;
        }
        if slot >= HOST_SLOTS {
            // T3.1 (`host_views` let these by only with the switch):
            // the view heap's records on the card (or the zero
            // page), and the verify counters.
            let (address, bytes) = if slot == victory_shader::emit::SLOT_RECORDS {
                crate::vkdesc::bindless::records_view()
            } else if slot == victory_shader::emit::SLOT_RECORD_VERIFY {
                crate::vkdesc::bindless::verify_view()
            } else {
                // The strides table (and the view table's records
                // after it, with the switch).
                (self.b.strides.address, self.b.strides.bytes())
            };
            rec.set_root_view_range(self.bind, stage, index, address, bytes);
            return true;
        }
        false
    }

    /// Root view `index` of `stage` (the title's slot `slot`) from the root
    /// array: resolved to the card, named (and written, for a UAV), or a
    /// null.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn bind_view<'s>(
        &mut self,
        snap: &mut Arc<AddrTable>,
        rec: &mut Recorder,
        stage: Stage,
        index: u32,
        slot: u8,
        kind: RootViewKind,
        biased: bool,
        hash: &impl Fn() -> &'s str,
    ) {
        let sparse_dup = crate::vk_tex::sparse_dup::on();
        let (mut snap_seq, buffers_gen) = if self.view_cache.is_some()
            && !matches!(kind, RootViewKind::Cbv)
            && rec.is_quiet()
            && !sparse_dup
        {
            (snap.seq(), crate::title_buffers::generation())
        } else {
            (0, 0)
        };
        self.bind_view_with_gens(
            snap,
            rec,
            stage,
            index,
            slot,
            kind,
            biased,
            hash,
            &mut snap_seq,
            buffers_gen,
            sparse_dup,
        );
    }

    /// [`Self::bind_view`] with `snap.seq()`, `title_buffers::generation()`,
    /// and `sparse_dup::on()` hoisted once across a stage's view loop.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(super) fn bind_view_with_gens<'s>(
        &mut self,
        snap: &mut Arc<AddrTable>,
        rec: &mut Recorder,
        stage: Stage,
        index: u32,
        slot: u8,
        kind: RootViewKind,
        biased: bool,
        hash: &impl Fn() -> &'s str,
        snap_seq: &mut u64,
        buffers_gen: u64,
        sparse_dup: bool,
    ) {
        let null = |rec: &mut Recorder| match kind {
            RootViewKind::Cbv => rec.set_root_view(self.bind, stage, index, 0),
            _ => rec.set_root_view_range(self.bind, stage, index, 0, 0),
        };
        let Some(&Root::View(address)) = self.roots.get(usize::from(slot)) else {
            add_arg(self.counts, UNSET_VIEWS, 1);
            null(rec);
            return;
        };
        let cache_active = self.view_cache.is_some() && rec.is_quiet() && !sparse_dup;
        let can_cache = cache_active && !matches!(kind, RootViewKind::Cbv);
        if can_cache {
            let seq = *snap_seq;
            if let Some(vc) = self.view_cache.as_deref()
                && let Some(hit) = vc.get(self.bind, slot, address, kind, biased, seq, buffers_gen)
            {
                if hit.unknown_addr != 0 {
                    let mut unknown = self.unknown.get();
                    if unknown.add(hit.unknown_addr) {
                        self.unknown.set(unknown);
                    } else {
                        self.missed.set(true);
                    }
                }
                if hit.is_null {
                    null(rec);
                } else {
                    rec.set_root_view_range(self.bind, stage, index, hit.at, hit.room);
                }
                return;
            }
        }
        let resolved = match self.home_cache.as_deref_mut() {
            Some(hc) => hc.resolve(self.b, snap, address, None),
            None => homes::resolve(self.b, snap, address, None),
        };
        let Ok(r) = resolved else {
            if cache_active {
                *snap_seq = snap.seq();
            }
            add_arg(self.counts, VIEW_MISSES, 1);
            self.missed.set(true);
            null(rec);
            return;
        };
        // A shader that adds the view's bias is given the view from the 16
        // bytes below its address (`address & !15`); it adds the rest.
        let bias = if biased { address & 15 } else { 0 };
        let (at, room) = (r.address - bias, r.room + bias);
        // The title buffer holding the view, asked once for all three uses
        // below (they asked the tables up to three times a view).
        let extent = crate::title_buffers::extent(address);
        // A root view has no size: D3D12 takes all that is left of the
        // title's buffer (`draw::root_view`); the home's end (r.room) can be
        // GiBs of the title's CPU data, claimed as GPU writes for a UAV and
        // copied back stale (Neon review 12-03, runs 1172-1175).
        // `VICTORY_VK_ROOT_BY_BUFFER=0`: to the home's end, as before.
        let on = view_switches();
        let left = if on.by_buffer {
            extent.map_or(r.room, |(s, len)| r.room.min(s + len - address))
        } else {
            r.room
        };
        // Main 12-03 (run 1216: root views named 26 GB of distinct title
        // pages, each to its buffer's or home's end; the sparse pool backs
        // every named page on the card, D3D12's copies are system memory). A
        // CBV is at most 64 KiB (D3D12's `draw::root_view` clamps it too);
        // `VICTORY_VK_ROOT_VIEW_MB=n` caps a root SRV or UAV (unset: no cap).
        let known = extent.is_some();
        if !known {
            // T2.7: a buffer made later may hold it.
            let mut unknown = self.unknown.get();
            if unknown.add(address) {
                self.unknown.set(unknown);
            } else {
                self.missed.set(true);
            }
        }
        let left = match kind {
            RootViewKind::Cbv => left.min(1 << 16),
            _ => left.min(on.cap),
        };
        if matches!(kind, RootViewKind::Cbv) {
            // Fix 2's survey: alignment and size of the title's root CBVs.
            crate::vk_root_cbv_stats::note(address, at, slot, known.then_some(left), biased);
        }
        let named = Range::new(address, left);
        let site = match (kind, known) {
            (RootViewKind::Cbv, true) => "root-cbv",
            (RootViewKind::Cbv, false) => "root-cbv-unknown",
            (RootViewKind::Srv, true) => "root-srv",
            (RootViewKind::Srv, false) => "root-srv-unknown",
            (RootViewKind::Uav, true) => "root-uav",
            (RootViewKind::Uav, false) => "root-uav-unknown",
        };
        let srv_unknown = matches!((kind, known), (RootViewKind::Srv, false));
        if srv_unknown && on.srv_weak {
            // Past the D3D12 host's 4 MiB window, the pages under live
            // textures are left unbacked (`unknown_srv_split`).
            let (strong, weak) = unknown_srv_split(named);
            rec.note_named_as(strong, site);
            if let Some(weak) = weak {
                rec.note_named_weak_as(weak, "root-srv-unknown-weak");
            }
        } else {
            rec.note_named_as(named, site);
        }
        if srv_unknown {
            crate::vk_tex::sparse_dup::note_root_unknown(address, left, hash());
        }
        // H19 (`VICTORY_VK_ROOT_CBV_A16`): the shader reads root CBV rows
        // `Aligned 16` with no branch, so a root CBV is always bound on 16
        // bytes (`root_cbv_at`).
        let at = if matches!(kind, RootViewKind::Cbv) {
            root_cbv_at(at, on.cbv_a16)
        } else {
            at
        };
        // Main 12-03 (Neon review item 2): root SRV/UAVs below
        // minStorageBufferOffsetAlignment (16) when the shader adds no bias.
        if at % 16 != 0 && !matches!(kind, RootViewKind::Cbv) {
            static N: [std::sync::atomic::AtomicU64; 2] =
                [const { std::sync::atomic::AtomicU64::new(0) }; 2];
            let uav = matches!(kind, RootViewKind::Uav);
            let n = N[usize::from(uav)].fetch_add(1, Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::warn!(
                    uav,
                    count = n,
                    address = format_args!("{address:#x}"),
                    "vk: a root view below 16-byte alignment, no bias in the shader"
                );
            }
        }
        let mut is_null = false;
        match kind {
            RootViewKind::Cbv => rec.set_root_view(self.bind, stage, index, at),
            RootViewKind::Srv => rec.set_root_view_range(self.bind, stage, index, at, room),
            RootViewKind::Uav => {
                // Diagnostic (main 12-03, Neon review): a root UAV has no
                // size, so the claim ran to its home's end (GiBs of the
                // title's CPU data claimed as GPU writes, then copied back
                // stale). `VICTORY_VK_ROOT_UAV_MB=n` caps the claim.
                // Main 12-03 (run 1209: every pointer a copy-back replaced
                // was claimed by a root UAV in no known title buffer, its
                // claim 7.8 GB to the home's end). D3D12 binds a null view
                // there (`draw::root_uav`: no host copy, writes dropped).
                // `VICTORY_VK_ROOT_UAV_UNKNOWN`: `claim` (default, as
                // before), `noclaim` (bound to the home's end, nothing
                // claimed: the card's writes stay on the card), `null`
                // (D3D12's).
                static N: [std::sync::atomic::AtomicU64; 2] =
                    [const { std::sync::atomic::AtomicU64::new(0) }; 2];
                if known {
                    // Every root UAV bind of the render workers: counted
                    // from each thread's count (vk-render-words-opt).
                    std::thread_local! {
                        static KNOWN: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
                    }
                    add_batched(&N[1], &KNOWN, 64);
                } else {
                    // The first 64 one by one, for their lines.
                    std::thread_local! {
                        static UNKNOWN: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
                    }
                    let every = if N[0].load(Relaxed) < 64 { 1 } else { 64 };
                    if let Some((before, n)) = add_batched(&N[0], &UNKNOWN, every)
                        && (before == 0 || before.ilog2() != n.ilog2())
                    {
                        tracing::info!(
                            count = n,
                            known = N[1].load(Relaxed),
                            address = format_args!("{address:#x}"),
                            "vk: a root UAV in no known title buffer"
                        );
                    }
                }
                match (known, on.uav_unknown) {
                    (false, 2) => {
                        is_null = true;
                        null(rec);
                    }
                    (false, 1) => {
                        // Written, not claimed: later clamps stay inline.
                        rec.note_unknown_writer();
                        rec.set_root_view_range(self.bind, stage, index, at, room)
                    }
                    _ => {
                        rec.note_gpu_write_as(
                            Range::new(address, left.min(on.uav_cap)),
                            "root-uav",
                        );
                        rec.set_root_view_range(self.bind, stage, index, at, room);
                    }
                }
            }
        }
        if cache_active {
            let cur_seq = snap.seq();
            if can_cache
                && cur_seq == *snap_seq
                && let Some(vc) = self.view_cache.as_deref_mut()
            {
                vc.put(
                    self.bind,
                    slot,
                    address,
                    kind,
                    biased,
                    cur_seq,
                    buffers_gen,
                    CachedView {
                        at,
                        room,
                        unknown_addr: if known { 0 } else { address },
                        is_null,
                    },
                );
            } else {
                *snap_seq = cur_seq;
            }
        }
    }
}
