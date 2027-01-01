//! What a dispatch asks of its pipeline, in two lines (`VICTORY_VK_DISPATCH_FACTS`,
//! on; `=0`: of the pipeline, at every dispatch, as before).
//!
//! A dispatch went from the pipeline to its shaders, to the one's stage and hash (a
//! string each), to its translation, its facts and the list of the unordered views in
//! its tables: ten lines, one after the other, that lie apart. A frame's dispatches
//! are of some hundreds of programs, most of them once or twice a list, so few of
//! these lines are in the caches. All that comes out of them is here, kept with the
//! pipeline and, once a list met it, beside the resolved one ([`FactsCache`]).
//!
//! A pipeline has none if its program takes a way of its own: one of the structure
//! builder's, one that is refused or not translated, one whose stage has no
//! [`StagePlan`], one with more than [`MOST`] such views. Its dispatches go as before.

use super::*;
use victory_vk::shader::pipeline::Ticket;

/// The switch, read at a recording's begin.
pub(in crate::vklist) fn dispatch_facts_on() -> bool {
    #[cfg(test)]
    match SET.load(Relaxed) {
        0 => {}
        s => return s == 2,
    }
    crate::toggled!("VICTORY_VK_DISPATCH_FACTS", on)
}

/// A test's A/B of it, 0: the environment decides; 1: off; 2: on.
#[cfg(test)]
pub(in crate::vklist) static SET: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// The most unordered views in tables that are listed here.
const MOST: usize = 12;

/// See the module.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::vklist) struct DispatchFacts {
    /// The compile pool's.
    pub(in crate::vklist) ticket: Ticket,
    pub(in crate::vklist) plan: &'static StagePlan,
    /// [`StageFacts::uav_roots`].
    pub(in crate::vklist) uav_roots: u64,
    /// The place of its shader among the pipeline's.
    pub(in crate::vklist) shader: u8,
    /// [`crate::pipeline::Translated::stores`].
    pub(in crate::vklist) stores: bool,
    /// It is the reflections' temporal resolve ([`is_temporal_resolve`]).
    pub(in crate::vklist) temporal: bool,
    /// It is `ComputeSceneHistogramDepthWeightedCS` ([`is_exposure_sums`]).
    pub(in crate::vklist) exposure_sums: bool,
    /// It is the reflections' own ([`is_reflections`]).
    pub(in crate::vklist) reflections: bool,
    /// Smooth-mist pass tag (`mist::MIST_*`: 0 none, 1 keep, 2 even-two, 3 even-one).
    pub(in crate::vklist) mist: u8,
    /// [`StageFacts::table_uavs`]: how many, their root slots and offsets.
    uavs: u8,
    slot: [u8; MOST],
    offset: [u32; MOST],
}

/// Whether the shader of `hash` is the reflections' resolve, which Ray
/// Reconstruction and Frame Generation look at.
pub(super) fn is_reflections(hash: &str) -> bool {
    hash.starts_with(crate::streamline::rr::REFLECTIONS)
}

/// The place of the compute shader among `shaders`.
pub(super) fn compute_shader(shaders: &[Arc<Shader>]) -> Option<usize> {
    // (No two stages' names begin alike: one byte, not a string.)
    let is = |s: &Arc<Shader>| s.stage.as_bytes().first() == Some(&b'c');
    shaders.iter().position(is)
}

impl DispatchFacts {
    pub(in crate::vklist) fn of(this: This) -> Option<DispatchFacts> {
        if crate::pipeline::is_builder(this) {
            return None;
        }
        let vk = crate::pipeline::vk_of(this)?;
        let (ticket, root) = (vk.compute_ticket()?, vk.compute_root()?);
        let shaders = crate::pipeline::shaders_of(this);
        let at = compute_shader(shaders)?;
        let shader = &shaders[at];
        let facts = shader.vk_facts()?;
        let plan = facts.plan.filter(|p| p.is_of(root))?;
        let n = facts.table_uavs.len();
        if n > MOST {
            return None;
        }
        let (mut slot, mut offset) = ([0; MOST], [0; MOST]);
        for (i, &(s, o)) in facts.table_uavs.iter().enumerate() {
            (slot[i], offset[i]) = (s, o);
        }
        // (Its first dispatch is why it is asked: noted before the pipeline is
        // waited for, as one that does not come is needed most.)
        vk.note_dispatch(shader);
        Some(DispatchFacts {
            ticket,
            plan,
            uav_roots: facts.uav_roots,
            shader: u8::try_from(at).ok()?,
            stores: shader.translated()?.stores,
            temporal: is_temporal_resolve(&shader.hash),
            exposure_sums: is_exposure_sums(&shader.hash),
            reflections: is_reflections(&shader.hash),
            mist: mist::step_of(&shader.hash),
            uavs: n as u8,
            slot,
            offset,
        })
    }

    /// Its unordered views in tables: (root slot, table dword).
    #[inline]
    pub(in crate::vklist) fn table_uavs(&self) -> impl Iterator<Item = (u8, u32)> + '_ {
        let n = usize::from(self.uavs).min(MOST);
        self.slot[..n]
            .iter()
            .copied()
            .zip(self.offset[..n].iter().copied())
    }

    #[cfg(test)]
    pub(in crate::vklist) fn test_stub(ticket: u64) -> Self {
        let plan: &'static StagePlan = Box::leak(Box::new(StagePlan::empty_for_test()));
        DispatchFacts {
            ticket: Ticket(ticket),
            plan,
            uav_roots: 0,
            shader: 0,
            stores: false,
            temporal: false,
            exposure_sums: false,
            reflections: false,
            mist: 0,
            uavs: 0,
            slot: [0; MOST],
            offset: [0; MOST],
        }
    }
}
