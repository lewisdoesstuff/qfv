//! What binding a stage needs to know of its translation, worked out once per
//! shader instead of at every draw.

use super::*;

/// Wave 12B (`VICTORY_VK_RECORD_OPT`, on unless `0`; read through
/// `toggled!` at each recording's begin, so an in-run A/B flips it between
/// recordings): the recording hot path with what it asked at every bind
/// found once per shader ([`StageFacts`]), per-list caches of the resolved
/// pipelines (graphics and compute, [`PipeCache`]), heaps generations that
/// move only when the heaps change, scratch lists kept across calls, and in
/// the recorder a layout change that sets the heap offsets without binding
/// the descriptor buffers again (`Recorder::set_record_opt`). Off: the
/// recording as at `8e78a4ab7`.
pub(crate) fn record_opt_on() -> bool {
    crate::toggled!("VICTORY_VK_RECORD_OPT", on)
}

/// Wave 28A (`VICTORY_VK_W28A_REC_OPT`, on unless `0`; read through
/// `toggled!` at each recording's begin, so `VICTORY_BENCH_AB` /
/// `VICTORY_AB` flip it between recordings): the recorder's set-2 records
/// (`Recorder::set_w28a`: root-view descriptors packed directly, no
/// `vkGetDescriptorEXT`; only the written span copied into the ring; counts
/// added once a recording) and `bind_stage`'s root views from the shader's
/// [`StageFacts::views`] plan. Off: as at `bd5960526`.
pub(crate) fn w28a_rec_opt() -> bool {
    crate::toggled!("VICTORY_VK_W28A_REC_OPT", on)
}

/// Wave 28A: stage binds that took the [`StageFacts::views`] plan (the
/// `vk w28a rec (10 s)` line; added from each thread's count every 64).
pub(crate) static W28A_PLAN_BINDS: AtomicU64 = AtomicU64::new(0);

/// Wave 28A: one root view of a stage's plan ([`StageFacts::views`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ViewPlan {
    pub(super) kind: RootViewKind,
    pub(super) slot: u8,
    /// [`StageFacts::biased`] of the slot, found once.
    pub(super) biased: bool,
    /// The slot may be one `bind_stage` gives itself (the memory path's,
    /// a lifted ray query's TLAS, a host slot): the full per-slot tests run.
    /// Clear: a title root view ([`Args::bind_view`]) whatever the switches.
    pub(super) special: bool,
}

/// Wave 12B: what a stage's binding reads of its translation at every
/// bind, found once per translation (`Shader::vk_facts`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct StageFacts {
    /// [`uses_memory`].
    pub(crate) uses_memory: bool,
    /// [`stage_roots`].
    pub(crate) roots: Option<u64>,
    /// The root slots below 64 whose view the shader adds the bias to
    /// (`USER_VIEW_BIAS` user data), by bit.
    pub(crate) bias: u64,
    /// Such a slot from 64 up (then the user data is looked through).
    pub(crate) bias_high: bool,
    /// Its descriptor-table UAVs: (root slot, dword offset in the table), in
    /// the order of `Translated::used`.
    pub(crate) table_uavs: Box<[(u8, u32)]>,
    /// [`uav_table_roots`] of this shader alone.
    pub(crate) uav_roots: u64,
    /// Wave 28A: the stage's root views in `bind_stage`'s order
    /// ([`view_slots`]), each with its bias and class found once.
    pub(crate) views: Box<[ViewPlan]>,
    /// Wave 28A: every root view is a title slot or the strides table, so
    /// [`host_views`] passes whatever the switches (not asked per bind).
    pub(crate) plain_views: bool,
}

impl StageFacts {
    pub(crate) fn of(t: &crate::pipeline::Translated) -> StageFacts {
        let host = &t.host;
        let mut bias = 0u64;
        let mut bias_high = false;
        for u in host
            .user_data
            .iter()
            .filter(|u| u.root == RootType::Other(USER_VIEW_BIAS))
        {
            if u.slot < 64 {
                bias |= 1 << u.slot;
            } else {
                bias_high = true;
            }
        }
        let table_uavs: Box<[(u8, u32)]> = t
            .used
            .iter()
            .filter(|u| u.kind == victory_shader::ResourceType::Uav && u.root == RootType::Table)
            .map(|u| (u.slot, u.table_offset_dwords))
            .collect();
        let uav_roots = table_uavs
            .iter()
            .fold(0, |m, &(slot, _)| m | root_bit(usize::from(slot)));
        let mut facts = StageFacts {
            uses_memory: uses_memory(host),
            roots: stage_roots(host),
            bias,
            bias_high,
            table_uavs,
            uav_roots,
            views: Box::new([]),
            plain_views: false,
        };
        facts.views = view_slots(host)
            .into_iter()
            .flat_map(|(kind, slots)| slots.iter().map(move |&slot| (kind, slot)))
            .map(|(kind, slot)| ViewPlan {
                kind,
                slot,
                biased: facts.biased(host, slot),
                special: slot == victory_shader::emit::SLOT_MEMORY
                    || slot == victory_shader::emit::SLOT_FAULTS
                    || crate::vkrt::is_tlas_slot(slot)
                    || slot >= HOST_SLOTS,
            })
            .collect();
        facts.plain_views = view_slots(host)
            .iter()
            .all(|(_, slots)| slots.iter().all(|&s| s < HOST_SLOTS || s == SLOT_STRIDES));
        facts
    }

    /// Whether the view of root slot `slot` is given biased (as `bind_stage`
    /// looks it up in the user data).
    pub(super) fn biased(&self, host: &HostShader, slot: u8) -> bool {
        if slot < 64 {
            self.bias & (1 << slot) != 0
        } else {
            self.bias_high
                && host
                    .user_data
                    .iter()
                    .any(|u| u.slot == slot && u.root == RootType::Other(USER_VIEW_BIAS))
        }
    }
}

/// Wave 12B: [`uav_table_roots`] from the shaders' facts.
pub(super) fn facts_uav_roots(shaders: &[Arc<crate::pipeline::Shader>]) -> Option<u64> {
    let mut mask = 0;
    for s in shaders {
        mask |= match s.vk_facts() {
            Some(f) => f.uav_roots,
            None => uav_table_roots(std::slice::from_ref(s))?,
        };
    }
    Some(mask)
}

/// Wave 12B: a stage's [`stage_roots`], from its facts when `opt`.
pub(super) fn shader_stage_roots(shader: &Shader, opt: bool) -> Option<u64> {
    if opt && let Some(f) = shader.vk_facts() {
        return f.roots;
    }
    shader.translated().and_then(|t| stage_roots(&t.host))
}
