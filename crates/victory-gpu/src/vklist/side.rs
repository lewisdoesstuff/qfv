//! A title list under vk: everything its recording needs between the title's
//! calls ([`Side`]), and how one is made.
//!
//! Ownership: a side belongs to its list and is reached only under the list's
//! lock, so nothing in it is atomic or locked by itself.

use super::*;

/// Slots of a bound table `note_unwritten_tables` looks at (r1q).
pub(super) const TABLE_LOOK: u32 = 8;
/// Bytes of one record in the title's view heap (`descriptor::increment`).
pub(super) const TITLE_RECORD: usize = 32;

/// The view heap (not samplers) of `heaps` that holds `handle`: its start
/// and the handle's slot.
pub(super) fn view_table(heaps: &[usize; 2], handle: u64) -> Option<(u64, u32)> {
    heaps
        .iter()
        .filter(|&&h| h != 0)
        .map(|&h| crate::descriptor::heap(h as This))
        .filter(|h| !h.samplers())
        .find_map(|h| h.index(handle).map(|i| (h.start, i)))
}

/// The title's record at `slot` of the view heap at `heap_start`, read
/// through the memory engine (class B through its page bytes: never a
/// fault, never a fetch), `None` if it cannot be read.
pub(super) fn title_record(heap_start: u64, slot: u32) -> Option<[u8; TITLE_RECORD]> {
    let b = crate::backend::vk()?;
    let mut r = [0u8; TITLE_RECORD];
    let at = heap_start + u64::from(slot) * TITLE_RECORD as u64;
    b.engine.read_bytes(at, &mut r).then_some(r)
}

/// A title list under vk.
pub(crate) struct Side {
    pub(super) b: &'static Backend,
    /// The queue the list's type executes on (Wave 17B: its recordings'
    /// command buffers are of that queue's family, `Recorder::begin_on`).
    pub(super) queue: QueueKind,
    /// The address snapshot of this recording.
    pub(super) snap: Arc<AddrTable>,
    pub(super) phase: Phase,
    /// The title's root arrays: graphics (0) and compute (1).
    pub(super) roots: [Vec<Root>; 2],
    /// The bound pipeline (a title object's address, 0: none).
    pub(super) pipeline: usize,
    /// The bound heaps (views, samplers): title descriptor heap objects.
    pub(super) heaps: [usize; 2],
    /// Cached `[start, end)` byte ranges of `heaps` (updated in `set_heaps`,
    /// avoiding pointer chases into title heap COM objects on every table bind).
    pub(super) heap_ranges: [(u64, u64); 2],
    /// Why the recording failed, set by a call and kept for Close.
    pub(super) failed: Option<String>,
    /// The title's mask of samples for each pixel of a quad: sixteen bits a
    /// pixel ([`Side::set_quad_mask`]).
    pub(super) quad_mask: u64,
    /// The title's topology (0: none set yet).
    pub(super) topology: u32,
    /// The index buffer view and the vertex buffer views the title set.
    pub(super) index: IndexView,
    pub(super) vertex: [VertexView; 32],
    /// Bitmask of vertex buffer slots set since the last reset (for O(popcount) clear).
    pub(super) vertex_set: u32,
    pub(super) targets: Targets,
    /// The room of the set bound before `targets`, and of the textures a set
    /// is made of, empty between calls ([`Side::set_targets`]).
    pub(super) targets_spare: Targets,
    pub(super) targets_made: Vec<Held>,
    /// The textures this recording names (targets): held until it has run
    /// or the list is reset (the P2b contract: a list holds its `Arc`s), with
    /// the image snapshot each was recorded against (WP-20b). At Close they
    /// move into the [`ListKeep`] of the closed recording.
    pub(super) holds: Vec<Held>,
    /// This recording's uses of alias-pool images (`vk_alias_own`); at
    /// Close they move into its [`ListKeep`] too.
    pub(super) alias: crate::vk_alias_own::InList<Arc<crate::vk_tex::TexImage>>,
    /// The pooled images the last draw's table UAVs named (noted again at
    /// each draw whose bound state did not change).
    pub(super) alias_draw_uavs: Vec<Arc<crate::vk_tex::TexImage>>,
    /// The pooled images bound as writable targets (colour, and depth not
    /// bound read-only): noted at each draw, not at the bind (main 12-07: a
    /// bind no draw writes through took tiles it never wrote).
    pub(super) alias_bound: Vec<Arc<crate::vk_tex::TexImage>>,
    /// `alias.change_gen()` after `alias_bound` was last noted on a draw;
    /// cleared on `set_targets`, `reset`, and `discard`.
    pub(super) alias_bound_gen: Option<u32>,
    /// The texback textures this recording writes (`crate::vk_texback`),
    /// each once: read back into the down ring at Close.
    pub(super) back: Vec<Arc<VkTexture>>,
    /// The texback textures bound as colour targets, moved into `back` at
    /// the next draw (a bind no draw writes through writes nothing).
    pub(super) back_bound: Vec<Arc<VkTexture>>,
    /// An Execute took this recording already.
    pub(super) ran: bool,
    /// What the value, indirect and query calls keep (P7).
    pub(super) values: values::State,
    /// Wave 19G: 1-entry cache of the last resolved graphics `Pipeline` for
    /// `(pipeline_ptr, color_formats[..n], n, depth_format, samples, ia_rects)`,
    /// avoiding `vkpipe::graphics` + `wait_ticket` locks on consecutive draws.
    pub(super) last_gfx_pipe: Option<(usize, [u32; 8], u8, u32, u32, bool, Pipeline)>,
    /// Wave 44: per-list mutation generations + 1-entry memo caches to skip
    /// redundant `bind_stage`, `claim_table_uavs`, and VB/IB resolution across
    /// consecutive draws with unchanged state.
    pub(super) roots_gen: [u64; 2],
    pub(super) heaps_gen: u64,
    pub(super) vb_gen: u64,
    pub(super) ib_gen: u64,
    pub(super) last_gfx_bind: Option<(usize, u64, u64)>,
    /// Whether the pipeline of `last_gfx_bind` has a decoration-bake shader
    /// (`draw::BAKE_PIXEL_SHADERS`), tested when the bind changes.
    pub(super) last_bake: bool,
    pub(super) last_vb_bound: Option<(u32, u64)>,
    pub(super) last_ib_bound: Option<u64>,
    /// T2.7: per bind point (graphics, compute), the root slots set since
    /// its last complete bind and what each stage of that bind read
    /// ([`BindMemo`]): a bind of the same pipeline under the same heaps
    /// gives the recorder again only the stages whose roots changed.
    pub(super) memo: [BindMemo; 2],
    /// Bitmask of bind points (`1 << 0` graphics, `1 << 1` compute) whose
    /// `memo` was touched since the last reset.
    pub(super) memo_dirty: u8,
    /// `memo` and `vertex` are as a reset leaves them while these generations
    /// (roots, vertex buffers) stand ([`Side::note_binds`]).
    pub(super) unbound_at: Option<([u64; 2], u64)>,
    /// T2.7: the vertex slots the input layout of pipeline `.0` reads
    /// (computed when the pipeline changes, not at every draw).
    pub(super) last_used: Option<(usize, u32)>,
    /// T2.7: root-constant buffers of earlier recordings and of slots that
    /// became another kind of root, reused by `set_constants` (one
    /// allocation each time a slot became constants: uProf 1777's
    /// `mi_malloc_aligned` on the render workers).
    pub(super) spare_constants: Vec<Vec<u32>>,
    /// `VICTORY_VK_HW_RT=1`: the scratch and the structures this recording's
    /// ray-tracing builds use (`crate::vkrt`); at Close it goes with the
    /// `Executable`, which keeps it until the list has run its last time.
    pub(super) rt: Option<Arc<crate::vkrt::RtKeep>>,
    /// The stats overlay's `RES` (`res_meter`): the first viewport the title
    /// set (width, height) and the draws recorded since the viewport or the
    /// targets last changed, given to the meter when they change and at
    /// close. A plain count a draw, no atomic.
    pub(super) res_viewport: (u32, u32),
    pub(super) res_draws: u32,
    /// Draws and dispatches recorded, and their recording time (ns, for
    /// [`REC_CPU_NS`]), not yet added to the shared counters: added at Close
    /// and when the recording is dropped ([`Side::flush_counts`]).
    /// vk-render-words-opt (WPR 1763, uProf 1761: `Side::draw` #2 on all
    /// five render workers): two shared adds a draw bounced their lines
    /// between the render workers.
    pub(super) pend: Pending,
    /// With `pend`: what the binds found missing ([`ArgCounts`]).
    pub(super) arg_counts: ArgCounts,
    /// Draws and dispatches since the last timed one ([`rec_time_every`]).
    pub(super) time_tick: u32,
    /// Wave 12B: [`record_opt_on`] for this recording (read at its begin).
    pub(super) opt: bool,
    /// Wave 28A: [`w28a_rec_opt`] for this recording (read at its begin).
    pub(super) w28a: bool,
    /// Wave 12B: this recording's graphics and compute pipelines
    /// ([`PipeCache`]; with `opt`).
    pub(super) gfx_pipes: PipeCache<GfxKey, GFX_CACHE>,
    /// Their forms that leave pixels of a quad out, once made.
    pub(super) fade_pipes: PipeCache<GfxKey>,
    /// Wave H14d: 1-entry fast path for consecutive draws using the same
    /// `(pipeline, targets_gen, ia_rects)` without constructing/hashing `GfxKey`.
    ///
    /// The number of the bound targets for a pipeline: with `target_ids` that of
    /// their formats and samples in `targets_seen`, else new for each set.
    pub(super) targets_gen: u64,
    pub(super) target_ids: bool,
    pub(super) targets_seen: Vec<TargetsKey>,
    pub(super) last_gfx_fast: Option<(usize, u64, bool, Pipeline)>,
    /// [`draw_facts_on`] for this recording, and the facts of the pipelines it
    /// drew with.
    pub(super) draw_facts: bool,
    pub(super) facts: FactsCache,
    /// [`dispatch_facts_on`] for this recording, and the same of the pipelines it
    /// dispatched with.
    pub(super) dispatch_facts: bool,
    pub(super) computes: FactsCache<DispatchFacts>,
    /// Cross-list TLS pipeline cache switch and epoch captured at `begin()`.
    pub(super) pipe_tls: bool,
    pub(super) pipe_tls_epoch: PipeTlsEpoch,
    /// Per-recording resolved root-view slot cache (`VICTORY_VK_VIEW_SLOT_CACHE`).
    pub(super) view_cache_on: bool,
    pub(super) view_cache: ViewSlotCache,
    /// Per-`Side` 4-entry address-table home cache (avoids TLS lookups per view).
    pub(super) home_cache: HomeCache,
    /// `VICTORY_VK_ROOT_HOMES` read once at `begin()`.
    pub(super) root_homes: bool,
    /// [`bind_memo_on`] for this recording (it was asked at every root call).
    pub(super) bind_memo: bool,
    /// The calls of this recording are named one by one: breadcrumbs
    /// (`Recorder::crumbs_on`) or `victory_vk::list::card_time`. (Both are of the
    /// process; they were asked at every bind.)
    pub(super) tagged: bool,
    pub(super) cmp_pipes: PipeCache<usize, CMP_CACHE>,
    /// Wave 12B: per stage of pipeline `.0` (its `VkPso::stages` order), the
    /// index of its shader among `shaders_of` (`u8::MAX`: none), found when
    /// the pipeline changes and not at every bind (with `opt`).
    pub(super) stage_shaders: Option<(usize, [u8; MEMO_STAGES])>,
    /// Wave 12B: the pipeline `last_bake` was found for (with `opt` the
    /// bake list is tested when the pipeline changes, not at every bind).
    pub(super) bake_pipe: Option<usize>,
    /// Wave 12B: `twin_uses`' twins and pooled images, their room kept
    /// across dispatches (with `opt`).
    pub(super) scratch_twin: TwinUses,
    /// Wave 12B: the holds of the last closed recording, so the next one's
    /// list starts that large (with `opt`; it moves into the `Executable`
    /// at each Close and grew from empty again).
    pub(super) holds_cap: usize,
    /// Wave 17A: [`crate::vkrt::w17a_opt`] for this recording (read at its
    /// begin, so an A/B lap flip never splits one).
    pub(super) w17a: bool,
    /// Wave 17A: the depth textures whose twins hold this recording's
    /// writes, not yet copied back ([`Side::flush_twins`]).
    pub(super) twin_pending: Vec<TwinPending>,
    /// Wave 17A: depth textures this recording discarded (a whole-texture
    /// discard barrier) with nothing recorded since that could have written
    /// them: a dispatch that writes their twins needs no copy into them.
    pub(super) twin_fresh: Vec<Arc<VkTexture>>,
    /// Wave 17A: the title's structure builds not yet recorded, title order
    /// ([`Side::record_rt_op`], [`Side::flush_rt`]).
    pub(super) rt_pending: Option<Vec<crate::vkrt::OwnedBuild>>,
    /// A whole-view depth clear not yet recorded ([`held_clear`]).
    pub(super) held_clear: Option<held_clear::HeldClear>,
    /// H23: [`crate::vkpipe::rec_opt_on`] for this recording (read at its
    /// begin, so an A/B flip never splits one).
    pub(super) rec_opt: bool,
    /// H23: the split's marks of the draw being sampled ([`SplitMarks`]).
    pub(super) split_marks: SplitMarks,
    /// Room for a stage's user-data words ([`user_words_into`]).
    pub(super) words: Words,
    /// H23: split samples taken, for the on-processor sample (1 in 8).
    pub(super) cpu_n: u32,
    /// Wave C (DLSS RR): the G-buffer pass whose targets are copied when
    /// it ends ([`rr`]).
    pub(super) rr_pending: Option<rr::Pending>,
    /// Wave C: RR's and the bias mask's images this recording names, held
    /// with it until it has run (at Close they go with the `Executable`).
    pub(super) rr_keep: Vec<Arc<dyn std::any::Any + Send + Sync>>,
    /// Zero-rewarm `draw_state_clean` fast-path state and 1-slot indirect
    /// signature / argument-buffer caches.
    pub(super) draw_fp: DrawFastPath,
    /// Zero-rewarm compute `dispatch_fastpath` state (Wave I-A, I1a).
    pub(super) dispatch_fp: dispatch_fastpath::DispatchFastPath,
    /// Generation bumped only when a compute root table slot changes (I1b).
    pub(super) compute_table_gen: u64,
    /// Cached `twin_uses_into` key `(pipeline, heaps_gen, compute_table_gen)`
    /// for the entries currently stored in `scratch_twin` (I1b).
    pub(super) last_twin_key: Option<(usize, u64, u64)>,
}

/// Wave 17A: whether an enhanced texture barrier's subresource range
/// (`[first mip or index, mips, first slice, slices]`) names every
/// subresource of a texture of `(mips, layers)`: the all-subresources form
/// (index `u32::MAX` with no mip count), or a range from mip 0 and slice 0
/// over at least all of them.
pub(super) fn discard_covers(range: [u32; 4], (mips, layers): (u32, u32)) -> bool {
    let [first, n_mips, first_slice, n_slices] = range;
    if n_mips == 0 {
        return first == u32::MAX || (mips <= 1 && layers <= 1 && first == 0);
    }
    first == 0 && n_mips >= mips && first_slice == 0 && n_slices >= layers
}

/// Wave 17A: a depth texture whose twin holds writes of the recording that
/// are not in the depth texture yet: the planes and the subresources
/// ([`crate::vk_tex::twin::sub_mask`]) to copy back.
pub(super) struct TwinPending {
    pub(super) tex: Arc<VkTexture>,
    pub(super) planes: crate::vk_tex::twin::Planes,
    pub(super) mask: u64,
}

/// [`Side::pend`].
#[derive(Default)]
pub(super) struct Pending {
    pub(super) draws: u64,
    pub(super) dispatches: u64,
    pub(super) ns: u64,
    /// T2.7: stage binds given to the recorder, and those a [`BindMemo`]
    /// kept (their roots had not changed).
    pub(super) binds: u64,
    pub(super) kept: u64,
    /// Those that took a stage's plan ([`W28A_PLAN_BINDS`]).
    pub(super) planned: u64,
    /// The quad mask's counts ([`C::QuadMasks`] and those after it).
    pub(super) quads: [u64; QUAD_COUNTS],
    /// H23: the split's sums and counts ([`REC_SPLIT`], indices `SP_*`),
    /// added to the shared ones once a recording.
    pub(super) split: [u64; SP_N],
    /// Non-atomic `draw_fastpath` counters, flushed once a recording in
    /// `Side::flush_counts` (zero cross-core `LOCK XADD`s on the hot path).
    pub(super) draw_fp: [u64; draw_fastpath::FP_COUNT],
}

/// A side for a list made now, or `None` when the title's calls do not go to
/// the vk backend. `pipeline` is the list's initial pipeline.
pub(crate) fn new_side(pipeline: This, kind: u32) -> Option<Side> {
    let b = active()?;
    let mut side = Side {
        b,
        queue: crate::vkq::map_kind(kind),
        snap: b.addr(),
        phase: Phase::Submitted,
        roots: [Vec::new(), Vec::new()],
        pipeline: pipeline as usize,
        heaps: [0; 2],
        heap_ranges: [(0, 0); 2],
        failed: None,
        quad_mask: u64::MAX,
        topology: 0,
        index: IndexView::default(),
        vertex: [VertexView::default(); 32],
        vertex_set: 0,
        targets: Targets::default(),
        targets_spare: Targets::default(),
        targets_made: Vec::new(),
        holds: Vec::new(),
        alias: Default::default(),
        alias_draw_uavs: Vec::new(),
        alias_bound: Vec::new(),
        alias_bound_gen: None,
        back: Vec::new(),
        back_bound: Vec::new(),
        ran: false,
        values: values::State::default(),
        last_gfx_pipe: None,
        roots_gen: [0; 2],
        heaps_gen: 0,
        vb_gen: 0,
        ib_gen: 0,
        last_gfx_bind: None,
        last_bake: false,
        last_vb_bound: None,
        last_ib_bound: None,
        memo: Default::default(),
        memo_dirty: 0,
        unbound_at: None,
        last_used: None,
        spare_constants: Vec::new(),
        rt: None,
        res_viewport: (0, 0),
        res_draws: 0,
        pend: Pending::default(),
        arg_counts: Default::default(),
        time_tick: 0,
        opt: false,
        gfx_pipes: PipeCache::new(),
        fade_pipes: PipeCache::new(),
        targets_gen: 0,
        target_ids: false,
        targets_seen: Vec::new(),
        last_gfx_fast: None,
        draw_facts: false,
        facts: FactsCache::new(),
        dispatch_facts: false,
        computes: FactsCache::new(),
        pipe_tls: false,
        pipe_tls_epoch: PipeTlsEpoch::default(),
        view_cache_on: false,
        view_cache: ViewSlotCache::new(),
        home_cache: HomeCache::new(),
        root_homes: false,
        bind_memo: false,
        tagged: false,
        cmp_pipes: PipeCache::new(),
        stage_shaders: None,
        bake_pipe: None,
        scratch_twin: (Vec::new(), Vec::new()),
        holds_cap: 0,
        w17a: false,
        w28a: false,
        twin_pending: Vec::new(),
        twin_fresh: Vec::new(),
        rt_pending: None,
        held_clear: None,
        rec_opt: false,
        split_marks: SplitMarks::default(),
        words: Default::default(),
        cpu_n: 0,
        rr_pending: None,
        rr_keep: Vec::new(),
        draw_fp: DrawFastPath::new(),
        dispatch_fp: dispatch_fastpath::DispatchFastPath::new(),
        compute_table_gen: 0,
        last_twin_key: None,
    };
    side.begin();
    Some(side)
}

impl Drop for Side {
    fn drop(&mut self) {
        self.discard();
    }
}
