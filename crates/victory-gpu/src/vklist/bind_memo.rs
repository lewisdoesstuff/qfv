//! What the last complete bind of a bind point read, and which root slots
//! changed since: a stage none of whose slots changed is not bound again.
//!
//! Invariant: a stage is kept only if every root slot its binding reads
//! ([`stage_roots`]) is unmarked and the heaps and layout are the ones it was
//! bound with.

use super::*;

/// The most stages of a pipeline a [`BindMemo`] keeps masks for (vertex,
/// hull, domain, geometry, pixel; or amplification, mesh, pixel).
pub(super) const MEMO_STAGES: usize = 8;

/// T2.7 (`VICTORY_VK_BIND_MEMO`, on unless `0`): any root call used to make
/// the next draw give the recorder every stage's arguments again. A stage's
/// arguments are a function of the pipeline, the bound heaps and the root
/// slots its user data and root views read ([`stage_roots`]); the
/// recorder keeps each stage's part of the push block until it is set
/// again. So when only roots changed since the last complete bind of the
/// same pipeline under the same heaps, a stage none of whose slots changed
/// would be given the same words and views: it is left as it is.
/// Read through `toggled!`, so an in-run A/B can flip it.
pub(super) fn bind_memo_on() -> bool {
    crate::toggled!("VICTORY_VK_BIND_MEMO", on)
}

/// The bit of root slot `slot` in a [`BindMemo`] mask: slots from 63 up
/// share the top bit (a change to any of them counts for all).
pub(super) fn root_bit(slot: usize) -> u64 {
    1u64 << slot.min(63)
}

/// T2.7: the title root slots a stage's binding reads (its user data and
/// root views, as [`Args::bind_stage`] reads them), or `None` when it also
/// reads what can change without a root call (title memory by address, a
/// ray-tracing structure, the bindless records or verify counters): such a
/// stage is given again at every bind, as before.
pub(crate) fn stage_roots(host: &HostShader) -> Option<u64> {
    if uses_memory(host) {
        return None;
    }
    let mut mask = 0;
    for u in &host.user_data {
        mask |= root_bit(usize::from(u.slot));
    }
    for (_, slots) in view_slots(host) {
        for &slot in slots {
            if crate::vkrt::is_tlas_slot(slot) {
                return None;
            }
            if slot >= HOST_SLOTS {
                // The strides table is the backend's, made once.
                if slot == SLOT_STRIDES {
                    continue;
                }
                return None;
            }
            mask |= root_bit(usize::from(slot));
        }
    }
    Some(mask)
}

/// T2.7: the root slots of the descriptor-table UAVs `shaders` reach (what
/// `claim_table_uavs` and `pooled_uavs` read of the roots), or `None` when
/// one has no translation.
pub(super) fn uav_table_roots(shaders: &[Arc<crate::pipeline::Shader>]) -> Option<u64> {
    let mut mask = 0;
    for s in shaders {
        let t = s.translated()?;
        for u in t
            .used
            .iter()
            .filter(|u| u.kind == victory_shader::ResourceType::Uav && u.root == RootType::Table)
        {
            mask |= root_bit(usize::from(u.slot));
        }
    }
    Some(mask)
}

/// T2.7: what the last complete bind of one bind point read, and the root
/// slots set since ([`bind_memo_on`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BindMemo {
    /// Root slots set since the last complete bind ([`root_bit`]).
    pub(super) dirty: u64,
    /// That bind's (pipeline, heaps generation); `None`: there is none to
    /// build on (none yet, or one that did not finish).
    pub(super) base: Option<(usize, u64)>,
    /// Per stage (the pipeline's stage order), the root slots it read
    /// ([`stage_roots`]; `None`: given again at every bind).
    pub(super) stages: [Option<u64>; MEMO_STAGES],
    /// The root slots of the shaders' table UAVs ([`uav_table_roots`]).
    pub(super) uavs: Option<u64>,
    /// H23: per Vulkan stage (`Stage as usize`), what the recorder's part of
    /// the push block for that stage was last given from ([`StageKeep`]).
    pub(super) keep: [StageKeep; KEEP_STAGES],
    /// H23: per Vulkan stage, the root slots set since its `keep` was taken.
    pub(super) since: [u64; KEEP_STAGES],
}

/// H23: Vulkan stages a [`BindMemo`] keeps a [`StageKeep`] for (every
/// `Stage`: the recorder keeps one part of the push block per stage).
pub(super) const KEEP_STAGES: usize = 6;

/// H23: root views of a stage's layout a [`StageKeep`] holds (a layout with
/// more is never kept).
pub(super) const KEEP_VIEWS: usize = 12;

/// H23 (`VICTORY_VK_REC_OPT`): the last complete binding of one Vulkan stage
/// of a bind point. The recorder keeps each stage's arguments (its part of
/// the push block, `Recorder::set_user_data` / `set_root_view*`) until that
/// stage is given arguments again, whatever pipeline is bound between; a
/// stage's arguments are a function of its shader (and translation), the
/// part of its root layout `Args::bind_stage` reads (the user-data word
/// count and the root views' order), the bound heaps and the root slots of
/// [`stage_roots`]. So a stage bound again from the same shader and layout
/// under the same heaps, none of whose slots was set since, would be given
/// what it holds. This is T2.7's keep ([`BindMemo::keeps`]) for a stage
/// shared between pipelines (a vertex shader drawn with several pixel
/// shaders or states), which T2.7 keeps only when the pipeline is the same.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct StageKeep {
    /// The shader's address (0: nothing kept) and its translation's.
    pub(super) shader: usize,
    pub(super) translated: usize,
    /// The heaps generation it was bound under.
    pub(super) heaps: u64,
    /// Its [`stage_roots`].
    pub(super) mask: u64,
    /// The layout's `user_data_words` and `root_views` (each as
    /// [`view_word`]).
    pub(super) words: u32,
    pub(super) views: u8,
    pub(super) view: [u64; KEEP_VIEWS],
}

/// H23: a root view of a layout (register, kind) as one [`StageKeep`] word.
fn view_word(register: u32, kind: RootViewKind) -> u64 {
    let k = match kind {
        RootViewKind::Cbv => 0,
        RootViewKind::Srv => 1,
        RootViewKind::Uav => 2,
    };
    (u64::from(register) << 2) | k
}

/// H23: a shader's identity for a [`StageKeep`]: its address and its
/// translation's (`None` without a translation: never kept).
fn shader_ids(shader: &Shader) -> Option<(usize, usize)> {
    let t = shader.translated()?;
    Some((std::ptr::from_ref(shader) as usize, Arc::as_ptr(t) as usize))
}

impl StageKeep {
    /// What a complete binding of the shader `ids` ([`shader_ids`]) with
    /// `layout` under `heaps` gave, the stage reading root slots `mask`;
    /// `None` when it cannot be kept (a layout with more than [`KEEP_VIEWS`]
    /// root views).
    pub(super) fn of(
        ids: (usize, usize),
        layout: &RootLayout,
        heaps: u64,
        mask: u64,
    ) -> Option<StageKeep> {
        if ids.0 == 0 || layout.root_views.len() > KEEP_VIEWS {
            return None;
        }
        let mut view = [0u64; KEEP_VIEWS];
        for (w, &(r, k)) in view.iter_mut().zip(&layout.root_views) {
            *w = view_word(r, k);
        }
        Some(StageKeep {
            shader: ids.0,
            translated: ids.1,
            heaps,
            mask,
            words: layout.user_data_words,
            views: layout.root_views.len() as u8,
            view,
        })
    }

    /// Whether binding the shader `ids` with `layout` under `heaps` would
    /// give what this keep's binding gave (its roots unchanged is the
    /// caller's test).
    pub(super) fn same(&self, ids: (usize, usize), layout: &RootLayout, heaps: u64) -> bool {
        self.shader != 0
            && (self.shader, self.translated) == ids
            && self.heaps == heaps
            && self.words == layout.user_data_words
            && usize::from(self.views) == layout.root_views.len()
            && layout
                .root_views
                .iter()
                .zip(&self.view)
                .all(|(&(r, k), &w)| view_word(r, k) == w)
    }
}

impl BindMemo {
    /// Root slot `slot` was set to something else.
    pub(crate) fn set(&mut self, slot: u32) {
        let bit = root_bit(slot as usize);
        self.dirty |= bit;
        for s in &mut self.since {
            *s |= bit;
        }
    }

    /// H23: the root slots of `stage`'s binding, if the recorder holds what
    /// binding `shader` with `layout` under `heaps` would give it now: the
    /// stage was last bound from them and none of its slots was set since.
    pub(crate) fn stage_keeps(
        &self,
        stage: Stage,
        shader: &Shader,
        layout: &RootLayout,
        heaps: u64,
    ) -> Option<u64> {
        self.stage_keeps_ids(stage, shader_ids(shader)?, layout, heaps)
    }

    /// [`Self::stage_keeps`] of a shader by its [`shader_ids`].
    pub(super) fn stage_keeps_ids(
        &self,
        stage: Stage,
        ids: (usize, usize),
        layout: &RootLayout,
        heaps: u64,
    ) -> Option<u64> {
        let s = stage as usize;
        let k = self.keep.get(s)?;
        (k.mask & self.since[s] == 0 && k.same(ids, layout, heaps)).then_some(k.mask)
    }

    /// H23: `stage` was just given its arguments in full from `shader` and
    /// `layout` under `heaps`, reading root slots `mask` (`None`: it read
    /// something else too, or missed something; never kept).
    pub(crate) fn stage_done(
        &mut self,
        stage: Stage,
        shader: &Shader,
        layout: &RootLayout,
        heaps: u64,
        mask: Option<u64>,
    ) {
        self.stage_done_ids(stage, shader_ids(shader), layout, heaps, mask);
    }

    /// [`Self::stage_done`] of a shader by its [`shader_ids`] (`None`: none).
    pub(super) fn stage_done_ids(
        &mut self,
        stage: Stage,
        ids: Option<(usize, usize)>,
        layout: &RootLayout,
        heaps: u64,
        mask: Option<u64>,
    ) {
        let s = stage as usize;
        if s >= KEEP_STAGES {
            return;
        }
        self.keep[s] = match (ids, mask) {
            (Some(ids), Some(m)) => StageKeep::of(ids, layout, heaps, m).unwrap_or_default(),
            _ => StageKeep::default(),
        };
        self.since[s] = 0;
    }

    /// H23: what the recorder holds for `stage` is no longer known.
    pub(crate) fn stage_forget(&mut self, stage: Stage) {
        if let Some(k) = self.keep.get_mut(stage as usize) {
            *k = StageKeep::default();
        }
    }

    /// A bind of `pipeline` (with `stages` stages) under heaps generation
    /// `heaps` starts: whether it may keep stages of the last complete bind
    /// (`on`: [`bind_memo_on`] and no per-call tags wanted). Nothing builds
    /// on this memo again until [`Self::done`].
    pub(crate) fn start(&mut self, on: bool, pipeline: usize, heaps: u64, stages: usize) -> bool {
        let partial = on && stages <= MEMO_STAGES && self.base == Some((pipeline, heaps));
        self.base = None;
        partial
    }

    /// Whether stage `i` of a partial bind keeps what it was given.
    pub(crate) fn keeps(&self, partial: bool, i: usize) -> bool {
        partial && i < MEMO_STAGES && self.stages[i].is_some_and(|m| m & self.dirty == 0)
    }

    /// Whether a partial bind keeps the table UAVs claimed and pooled.
    pub(crate) fn keeps_uavs(&self, partial: bool) -> bool {
        partial && self.uavs.is_some_and(|m| m & self.dirty == 0)
    }

    /// The stage masks so far (a partial bind keeps those of kept stages).
    pub(crate) fn stages(&self) -> [Option<u64>; MEMO_STAGES] {
        self.stages
    }

    /// The table-UAV mask so far.
    pub(crate) fn uavs(&self) -> Option<u64> {
        self.uavs
    }

    /// The bind finished: what it read is what the next builds on.
    pub(crate) fn done(
        &mut self,
        pipeline: usize,
        heaps: u64,
        stages: [Option<u64>; MEMO_STAGES],
        uavs: Option<u64>,
    ) {
        self.dirty = 0;
        self.base = Some((pipeline, heaps));
        self.stages = stages;
        self.uavs = uavs;
    }
}
